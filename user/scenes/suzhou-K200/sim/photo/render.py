"""Render the moving articulated surfaces and a differential steel reflection."""
import argparse
import subprocess
import time
import cv2
import numpy as np
from foundation.rendering.api import SurfacePass
from foundation.runtime import ffmpeg_dir
from foundation.video import encoder_args
from photo.engine import Head, validate, WORK, OUT, SIM, VOLUME, float32, lens, MODELS, N
from photo.hose import Hose
from photo.shutter import Shutter
from photo.seams import Seams
from photo.lighting import empty_cell, exposure

FINISH={'white':1,'cobalt':2,'black':3,'dark':3,'rubber':3,'gasket':3,
        'silver':4,'steel':5,'bearing':5,'pearl':6,'green':7}
def finish(name):
    if name.startswith('carton_'):return 8
    if name.startswith('spacer_'):return 4
    return FINISH.get(name.split('_')[-1],0)

class Camera(Head):
    def __init__(self, qpos=None, gain=None, *, cell=empty_cell, **head_args):
        super().__init__(qpos, **head_args)
        self.gain=gain if gain is not None else exposure

        self.bind_pass("shade",WORK,"head","photoPass",11)
        self.grid=float32(lens(MODELS[self.sensor_name],4)@self.axes.T)
        self.materials=np.int32([finish(self.m.geom(k).name) for k in self.studio.ids]+[7])
        self.plate,self.table=cell() if cell else self.background()
        # Immutable calibration buffers may stay resident for the camera lifetime.
        for array in (self.direction, self.grid, self.table, self.plate):
            array.flags.writeable = False
        self.hose=Hose(self.m) if self.sensor_name=='head' else None
        self.seams=Seams(self)
        self.shutter=Shutter(self, **self.shutter_options())
        self.fg=np.empty((*VOLUME,4),'f')
        self.delta=np.empty_like(self.plate)
        self.shade=np.empty(VOLUME,'f')
        self.kernel=np.ones((3,3),'B')
        self.noise=np.random.default_rng(147).normal(0,.75,VOLUME).astype('f')
    def shutter_options(self):
        return {}
    def trace(self,inputs):
        """Trace this scene's moving surfaces into the compositing buffers."""
        self.studio.session.shade(inputs)
    def image(self,i):
        dist,idx=self.depth(i)
        b=self.d.body('carton')
        box=float32(np.vstack([b.xpos,b.xmat.reshape(3,3).T]))
        mask=(idx>=0).astype('B')
        active=cv2.dilate(mask,self.kernel)
        inputs=SurfacePass(self.eye,self.direction,self.grid,active,self.materials,box,self.table,
                self.plate,self.fg,self.delta,self.shade)
        self.trace(inputs)
        # Filter the differential term alone, preserving brush marks on the steel.
        im=cv2.GaussianBlur(self.delta,(13,13),2.1)
        im+=self.plate
        im*=cv2.merge((self.shade,)*3)
        channels=cv2.split(self.fg)
        im*=cv2.merge((1-channels[3],)*3)
        im+=cv2.merge(channels[:3])
        im*=float(self.gain(i))
        im=np.clip(im,0,255,out=im).astype('uint8')
        im=self.seams.apply(im,idx,dist)
        if self.hose is not None:
            im=self.hose.apply(self.d,im,np.minimum(dist,self.table[:,:,0]))
        # Apply lens transfer and ISP to new geometry only. The fixed radiance
        # plate already passed through the real sensor once.
        blur=cv2.GaussianBlur(im,(5,5),.655)
        soft=cv2.addWeighted(blur,1.33,cv2.GaussianBlur(blur,(7,7),1.32),-.33,0)
        cv2.copyTo(soft,active,im)
        im=self.shutter.apply(im,idx,i)
        noise=np.roll(self.noise, (i*23,i*7),axis=(0,1))
        im=cv2.add(im,cv2.merge((noise,)*3),dtype=cv2.CV_8U)
        if not np.array_equal(self.q[i],self.d.qpos):
            raise RuntimeError(f'Unexpected motion mutation at {i}')
        return im,mask

def render():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--proof',type=int,nargs='+',help='Render selected zero-based frames as PNGs only')
    args=p.parse_args()
    cv2.setNumThreads(1)
    validate()
    cam=Camera()
    start=time.monotonic()
    if args.proof:
        for i in args.proof:
            rgb,mask=cam.image(i)
            cv2.imwrite(str(WORK/f'new{i}.png'),rgb[:,:,::-1])
            print(i,round(time.monotonic()-start,3))
        return
    OUT.mkdir(parents=True,exist_ok=True)
    ff=ffmpeg_dir(SIM.parent)/'ffmpeg'
    temp=OUT/'head.tmp.mp4'
    maskfile=WORK/'dynamic.tmp.npy'
    masks=np.lib.format.open_memmap(maskfile,mode='w+',dtype=np.uint8,shape=(N,480,80))
    cmd=[str(ff),'-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','640x480','-r','30','-i','-',
         '-vf','scale=out_color_matrix=bt709:out_range=tv,format=yuv420p',
         *encoder_args(ff, crf=13, threads=3),'-colorspace','bt709','-color_trc','bt709','-color_primaries',
         'bt709','-movflags','+faststart',str(temp)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as enc:
        for i in range(N):
            rgb,mask=cam.image(i)
            masks[i]=np.packbits(mask,axis=1)
            enc.stdin.write(rgb.tobytes())
            if (i+1)%100==0 or i+1==N:
                print(f'{i+1}/{N} • {time.monotonic()-start:.1f} s',flush=True)
        enc.stdin.close()
        if enc.wait():
            raise subprocess.CalledProcessError(enc.returncode, enc.args)
    masks.flush()
    del masks
    maskfile.replace(WORK/'dynamic.npy')
    temp.replace(OUT/'head.mp4')

if __name__=='__main__':
    render()

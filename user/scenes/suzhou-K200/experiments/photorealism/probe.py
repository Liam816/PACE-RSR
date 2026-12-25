"""Head-camera ablations. Use photorealism.sh after a v1.0 six-view run."""
from pathlib import Path
import json, shutil, tempfile
import cv2
import numpy as np
import mujoco as mj
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from capture23.registration import rays
from capture23.model import XML,BASE
from optics import Render
import studio
import foundation.rendering
from foundation.runtime.native import compile_library

from capture23.solve import OUT as RESULTS
OUT=RESULTS/'head-analysis'
DATA=OUT/'data'
DATA.mkdir(exist_ok=True,parents=True)
SOURCE=BASE/'videos/observation.images.head/chunk-000/file-000.mp4'
N=2033
KEYS=[0,360,420,510,605,745,1082,1398,1550,1728,2032]
def crop(im,rect):
    x,y,r,b=rect
    return im[y:b,x:r]
def grey(im):
    return cv2.cvtColor(im,cv2.COLOR_RGB2GRAY)
def save(i,name,im):
    assert cv2.imwrite(str(DATA/f'{i}-{name}.png'),im[:,:,::-1])
def load(i,name):
    return cv2.imread(str(DATA/f'{i}-{name}.png'))[:,:,::-1].copy()
def frames():
    for key,video in [('real',SOURCE),('sim',OUT.parent/'head.mp4')]:
        cap=cv2.VideoCapture(str(video))
        assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT))==N
        for i in KEYS:
            cap.set(cv2.CAP_PROP_POS_FRAMES,i)
            ok,bgr=cap.read()
            assert ok
            save(i,key,bgr[:,:,::-1])
        cap.release()

def fit():
    # First frame only. Fit the aggregate angular response of light + material
    # in a fixed camera, not the BRDF or luminaire geometry individually.
    v,u=np.mgrid[255:350:3,156:456:3]
    r=rays(np.stack([u,v],axis=-1))
    azi=np.degrees(np.arctan2(r[:,:,1],r[:,:,0]))
    elev=np.degrees(np.arcsin(-r[:,:,2]))
    target=grey(load(0,'real'))[v,u].astype(float)
    old=grey(load(0,'sim'))[v,u].astype(float)
    lin=np.power((old/255+.055)/1.055,2.4)/1.055
    def loss(parameters):
        gain,cx,cy,a,b,skew,power=parameters
        x=(azi-cx-skew*(elev-cy))/a
        y=(elev-cy)/b
        radiance=gain*lin+power/(1+x*x+y*y)**2
        pre=radiance*1.055
        tone=np.where(pre>.705,1-.295/(1+np.maximum(pre-.705,0)/.295),pre)
        predicted=255*(1.055*np.power(tone,1/2.4)-.055)
        return (predicted-target).ravel()
    result=least_squares(loss,[.29,6.2,42,6,25,.13,1.9],
        bounds=([.12,2,32,2,4,-.5,.3],[.6,13,52,15,60,.6,7]),loss='soft_l1',f_scale=9)
    labels=['gain','cx','cy','a','b','skew','power']
    output=dict(zip(labels,result.x.tolist()))
    print('angular model',output,flush=True)
    (OUT/'angular-fit.json').write_text(json.dumps(output, indent=2))
    return output

def build_probe(directory,params):
    # No image data in the shader. Angular lobe fixed to world space.
    source = Path(foundation.rendering.__file__).parent
    src = (source / 'camera.cpp').read_text()
    target=' return diffuse+(reflection+bands)*fres*((1-.79f*rough2)*(.20f+.80f*ao));'
    assert src.count(target)==1
    hook='\n'.join(f' const float fit_{key}={v:.9f}f;' for key,v in params.items())
    hook+="""
 P baseLit=diffuse+(reflection+bands)*fres*((1-.79f*rough2)*(.20f+.80f*ao));
 if(m.tag==2 && ng.z>.94f){
   // Fixed-view hypothesis: broad angular return from ceiling in world coordinates.
   // Retain primary occlusion and test local reflected segments against scene geometry.
   float az=atan2f(ref.y,ref.x)*57.29578f,el=asinf(clip(ref.z))*57.29578f;
   float left=(az-fit_cx-fit_skew*(el-fit_cy))/fit_a;
   float up=(el-fit_cy)/fit_b;
   float light=fit_power/sq(1.f+left*left+up*up);
   float visible=clear(s,ctx,trace,bias,ref,1.5f)?1.f:0.f;
   P source=P{.995f,1.f,1.035f}*light;
   guide=guide*fit_gain+source;
   return baseLit*fit_gain+source*visible*(.52f+.48f*ao);
 }
 return baseLit;
"""
    (directory/'camera.cpp').write_text(src.replace(target,hook))
    shutil.copyfile(source/'embree_scene.hpp', directory/'embree_scene.hpp')
    compile_library(directory/'camera.cpp', directory/'work', 'camera')
    compile_library(directory/'camera.cpp', directory/'work', 'camera-wrist', wrist=True)


def make():
    frames()
    params=fit()
    m=mj.MjModel.from_xml_path(str(XML))
    d=mj.MjData(m)
    q=np.load(OUT.parent/'capture.npz')['qpos']
    with tempfile.TemporaryDirectory(prefix='k200-light-',dir=studio.HERE/'work') as tmp:
        tmp=Path(tmp)
        build_probe(tmp,params)
        for run,spp,shadows in [('base',2,2),('more',16,8),('fit',2,2)]:
            engine=Render(m,spp,shadows,static_cache=False,use_preferences=False,
                          library_dir=tmp/'work' if run=='fit' else None)
            for i in KEYS if run!='more' else [0,420,510,605,1082]:
                d.qpos[:]=q[i]
                mj.mj_forward(m,d)
                save(i,run,engine.frame(d,'head'))
                if run!='more':
                    # Rotate only right Link5 render geometries about the local joint origin.
                    body=d.body('Link5_R')
                    rot=Rotation.from_euler('z',180,degrees=True).as_matrix()
                    delta=body.xmat.reshape(3,3)@rot@body.xmat.reshape(3,3).T
                    for g in np.flatnonzero((m.geom_bodyid==body.id)&(m.geom_group==1)):
                        d.geom_xmat[g]=(delta@d.geom_xmat[g].reshape(3,3)).ravel()
                        d.geom_xpos[g]=body.xpos+delta@(d.geom_xpos[g]-body.xpos)
                    save(i,'wrist' if run=='base' else 'both',engine.frame(d,'head'))
                    np.testing.assert_array_equal(d.qpos,q[i])
                print(run,i,flush=True)
            del engine
if __name__=='__main__':make()

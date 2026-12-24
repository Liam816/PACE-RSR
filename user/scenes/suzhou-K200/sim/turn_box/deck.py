"""Reproject the empty fixed-camera plate onto the 600 mm turn-box cell."""
from functools import lru_cache
import cv2
import numpy as np
import build
from tables import DECK_LENGTH, DEPTH, H, LINE_LENGTH
from capture23.registration import sensor, rays
from capture23.verify import project
from photo.lighting import empty_cell as capture_cell, X, Y
from .scene import NEAR


def _map(image, x, y):
    return cv2.remap(image, np.float32(x), np.float32(y), cv2.INTER_CUBIC,
                     borderMode=cv2.BORDER_REPLICATE)


def _ramp(x):
    t=np.clip(x,0.,1.).astype('f')
    return t*t*(3-2*t)


def _mix(a,b,t):
    return a+(b-a)*t[:,:,None]


@lru_cache(None)
def _plate():
    rgb,source=capture_cell()
    eye=sensor('head')[0]
    uv=np.stack([X,Y],-1)
    rd=rays(uv)
    depth=(H-eye[2])/np.minimum(-1.e-5,rd[:,:,2])
    wx,wy,_=np.moveaxis(eye+rd*depth[...,None],-1,0)
    near,far=NEAR,NEAR+DEPTH
    seam,left=build.SEAM,build.SEAM+DECK_LENGTH
    corners=np.array([[near,left,H],[far,left,H],[far,seam,H],[near,seam,H]])
    # Corresponding survey points at the physical corners of the captured sheet.
    image=np.float32([[31,378],[148,244],[529,253],[638,410]])
    hom=cv2.getPerspectiveTransform(np.float32(project(corners)),image)
    sx,sy=np.moveaxis(cv2.perspectiveTransform(uv,hom),-1,0)
    # Separate the two planes at the near edge. Preserve the leg lengths in
    # view by interpolating to the lower border, avoiding a flat stretch.
    front=np.float32(project(np.stack([np.full(300,near),np.linspace(left,seam-LINE_LENGTH,300),np.full(300,H)],-1)))
    line=np.float32(np.interp(X,front[:,0],front[:,1]))
    longitudinal=Y-line
    row=np.stack([X,line],-1)
    ax=cv2.perspectiveTransform(row,hom)[:,:,0]
    # Preserve the direction of the ceiling reflection over the plane and
    # continue its horizontal reparameterisation smoothly over the front rim.
    spec=_ramp((X-110)/110)*_ramp((455-X)/125)
    tx=sx+(X-sx)*spec
    ax=ax+(X-ax)*spec
    ay=378+(ax-31)*32/607
    # Bring the foot rail down to the floor and extend the receiving edge.
    band=ay+longitudinal*.93
    t=_ramp((longitudinal-18)/(480-line-18))
    by=band+t*(478-(ay+(479-line)*.93))
    bx=ax-longitudinal*(X-306)*.00054*(_ramp((longitudinal-19)/60))
    support=_map(rgb,np.minimum(bx,639),by)
    # Extend the unobserved conveyor fascia using the near trim and adjacent struts.
    bx2=561+(X-546)*.4-longitudinal*.42
    frame_left=_map(rgb,bx2,430+np.maximum(longitudinal-23,0.)*.55)
    trim=_map(rgb,418-(X-550)*.72,399.5+(longitudinal-1)*.65-(X-550)*.036)
    trim=trim+12*np.cos(longitudinal[...,None]*.43)
    support=_mix(support,_mix(trim,frame_left,_ramp((longitudinal-23)/2)),_ramp((X-549)/4))
    sy=sy+(tx-sx)*(.024+.028*_ramp((sy-246)/152))
    desk=_map(rgb,tx,sy)
    # Sample a complete roller pitch from the far half of the plate, then
    # continue it over the part of the conveyor outside the source camera.
    k=np.clip((sy-253)/157,0.,1.)
    seam_x=529+109*k
    pitch=25.5+13*k
    count=(sx-seam_x-2)/pitch
    repeat=count-np.floor(count)
    row=253+np.minimum(k,.33)*157
    xr=529+109*np.minimum(k,.33)+2+repeat*(25.5+13*np.minimum(k,.33))
    rollers=_map(rgb,xr,row)
    desk=_mix(desk,rollers,_ramp((sx-624)/10)*_ramp((sy-251)/3))
    # The camera pose is fixed. Blend the raised lip and the table into the
    # stationary office behind the deck with a subpixel edge filter.
    reg=_ramp((sy-234-(sx-148)*.024)/1.8)*_ramp((sx-148+(sy-244)*.87)/2)
    frame=_mix(rgb,desk,reg)
    frame=_mix(frame,support,_ramp((longitudinal+1)/2))
    # Return reflection distances in metres along unit camera rays. The
    # static plate only modulates response on the three painted markers.
    edge=np.minimum.reduce([wx-near,far-wx,left-wy,wy-seam+LINE_LENGTH])
    coverage=_ramp(.5+edge/.0036)
    rr=_map(source[:,:,1],tx,sy).clip(0.,1.)
    paint=np.where((sy>343)&(tx>108)&(tx<475)&(longitudinal<-1),rr,1.)
    reflection=coverage*np.where(wy<seam,.38,paint)
    geom=np.stack([np.where(edge>=0,depth,10.),reflection],-1)
    return np.ascontiguousarray(np.clip(frame,0,255),'f'), np.ascontiguousarray(geom,'f')


def empty_cell():
    """Fixed RGB and per-pixel steel depth / reflectance for turn_box.scene."""
    return tuple(a.copy() for a in _plate())

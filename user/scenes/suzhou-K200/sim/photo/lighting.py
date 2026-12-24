"""Single-view radiance capture for the stationary parts of the cell.

The calibration uses only empty surface patches. Moving shadows, reflections
and occlusions are rendered at runtime, with scene units in metres.
"""
import cv2
import numpy as np
from capture23.source import BASE
from capture23.registration import rays, sensor
from tables import H
from photo.plate import background

VIDEO=BASE/'videos/observation.images.head/chunk-000/file-000.mp4'
Y,X=np.mgrid[:480,:640].astype('f')

def polygon(points,soft=.55):
    k=np.zeros((480,640),np.float32)
    cv2.fillPoly(k,[np.int32(np.array(points)*8)],1.,shift=3)
    if soft:
        k=cv2.GaussianBlur(k,(0,0),soft)
    return k

def window(cap,start):
    cap.set(cv2.CAP_PROP_POS_FRAMES,start)
    samples=[]
    for j in range(9):
        ok,im=cap.read()
        if not ok: raise EOFError(start+j)
        if j%2==0:samples.append(im[:,:,::-1])
    return np.median(np.stack(samples),axis=0).astype('f')

def empty_cell():
    cap=cv2.VideoCapture(str(VIDEO))
    try:
        # At the start the left and centre are empty. After the hand retreats,
        # the right table edge and the rollers are visible. Both time windows
        # are fixed, shared by the entire movie, and independent of its index.
        left=window(cap,20)
        right=window(cap,830)
    finally:
        cap.release()
    # Match the second exposure using a neutral strip on the empty worktop.
    k=np.s_[285:348,436:463]
    scale=np.clip(np.median(left[k]/np.maximum(right[k],10),axis=(0,1)),.80,.97)
    right*=scale
    weight=np.clip((X-418)/46,0,1)
    plate=left*(1-weight[...,None])+right*weight[...,None]
    # Bound the measurement to the visible steel and the thin raised lip.
    # The far field, legs and floor are reconstructed separately.
    support=polygon([(146,234),(642,246),(643,438),(39,395),(31,378),(146,243)])
    desk=polygon([(146,244),(528,253),(640,410),(31,378)])
    rollers=polygon([(529,253),(640,252),(640,407)])
    legs=background().astype('f')
    surface=legs+(plate-legs)*support[...,None]
    painted=polygon([(147,348),(179,356),(157,389),(129,386)],1.6)
    painted+=polygon([(293,379),(316,379),(315,404),(289,402)],1.3)
    painted+=polygon([(429,370),(452,371),(467,406),(443,405)],1.5)
    # The registered horizontal plane drives the reflection origins.
    rd=rays(np.stack([X,Y],axis=-1))
    distance=(H-sensor('head')[0][2])/np.minimum(-1.e-4,rd[:,:,2])
    reflectance=desk*(1.-np.minimum(1,painted)*.96)+rollers*.38
    return np.ascontiguousarray(surface), np.ascontiguousarray(np.stack(
        [np.where((desk+rollers)>.35,distance,10.),reflectance],axis=-1),dtype='f')

def exposure(i):
    # Smooth exposure envelope estimated from static neutral patches. These
    # gains are in display levels. Saturation is rolled off by the camera.
    return np.interp(i,[0,224,363,475,573,663,722,776,850,1105,1190,1280,1380,1480,1600,1710,1800,2032],
                      [1.,1.,.978,.972,.975,.976,1.,1.085,1.119,1.12,1.145,1.14,1.105,1.075,1.07,1.071,1.075,1.079])

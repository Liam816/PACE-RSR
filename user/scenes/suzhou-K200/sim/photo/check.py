"""Small regression test for the photometric pass, independent of the MP4 encoder."""
from hashlib import sha256

import cv2
import numpy as np

from .render import Camera
from .verify import identity


def main():
    cv2.setNumThreads(1)
    identity(True)
    cam=Camera()
    if cam.plate.shape!=(480,640,3) or not np.isfinite(cam.plate).all():
        raise ValueError('Invalid background dimensions or code values')
    hashes={}
    for i in (510,0,1082,1360,2032,510):
        rgb,mask=cam.image(i)
        np.testing.assert_array_equal(cam.d.qpos,cam.q[i])
        if mask.shape!=(480,640) or not 10000<mask.sum()<160000:
            raise ValueError(f'Dynamic coverage out of range at {i}')
        if not np.isfinite(cam.delta).all() or not np.isfinite(cam.fg).all():
            raise ValueError(f'Invalid radiance sample in frame {i}')
        if np.any(cam.delta[cam.table[:,:,1]==0]):
            raise ValueError('Reflection term outside worktop')
        checksum=sha256(rgb.tobytes()).hexdigest()
        if checksum!=hashes.setdefault(i,checksum):
            raise ValueError('Seeking to a previous pose did not replay its pixels exactly')
        if i==510:
            gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
            dark=gray[270:350,160:230].mean()
            bright=gray[270:350,263:310].mean()
            if bright-dark<110:
                raise ValueError('Top light reflection missing or faded')
        print(i+1,int(mask.sum()),checksum)
    if len(set(hashes.values()))!=5:
        raise ValueError('Frozen render')


if __name__=='__main__':
    main()

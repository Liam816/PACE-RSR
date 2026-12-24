"""Review synchronized head cameras as action excerpts or a full accelerated run."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .batch_render import FPS, render
from .varied_grid import make


def timeline(folders, full_speed=None):
    if full_speed is None:
        return np.concatenate([np.arange(a*FPS,b*FPS,3) for a,b in
                               [(10,22),(36,46),(51,62),(66,78)]])
    if full_speed < 1:
        raise ValueError('Full speed must be a positive integer')
    # Match batch_render.render's 30 Hz source frame count exactly. Include
    # the very last camera frame even when the stride does not divide it.
    last = max(max(1, round(json.loads((f/'summary.json').read_text())['duration_s']*FPS))
               for f in folders)-1
    return np.r_[np.arange(0,last,full_speed,dtype=np.int64),last]


def preview(root, count, *, full_speed=None, grid_only=False):
    cv2.setNumThreads(1)
    folders = [root/f'{i+1:02d}' for i in range(count)]
    frames = timeline(folders, full_speed)
    if not grid_only:
        for folder in folders:
            render(folder,preview=frames)
    if count>1:
        return make(root, root/'actions.mp4', frames, full_speed=full_speed)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--count',type=int,default=9,choices=[1,4,9])
    parser.add_argument('--full-speed',type=int,metavar='N',
                        help='Play the entire run at N times speed, including the final frame')
    parser.add_argument('--grid-only',action='store_true',
                        help='Reuse preview head videos recorded with the same timing')
    args=parser.parse_args()
    if args.grid_only and args.count==1:
        parser.error('--grid-only requires 4 or 9 trials')
    preview(args.root,args.count,full_speed=args.full_speed,grid_only=args.grid_only)

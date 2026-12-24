"""Full-length pixel comparison of a reference movie and a reproduction."""
import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np


def compare(first, second):
    a, b = (cv2.VideoCapture(str(p)) for p in (first, second))
    mae, mse = [], []
    try:
        for prop in (cv2.CAP_PROP_FRAME_COUNT, cv2.CAP_PROP_FPS, cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT):
            if not a.get(prop) or a.get(prop) != b.get(prop):
                raise ValueError('Video metadata mismatch')
        n = int(a.get(cv2.CAP_PROP_FRAME_COUNT))
        for i in range(n):
            ok1, x = a.read()
            ok2, y = b.read()
            if not (ok1 and ok2):
                raise EOFError(i)
            mae.append(cv2.norm(x,y,cv2.NORM_L1)/x.size)
            mse.append(cv2.norm(x,y,cv2.NORM_L2SQR)/x.size)
        if a.grab() or b.grab():
            raise ValueError('Unexpected frames past nominal duration')
    finally:
        a.release()
        b.release()
    return dict(frames=n, identical=sum(m==0 for m in mae), avg_mae=float(np.mean(mae)),
                p95_mae=float(np.percentile(mae,95)), max_mae=max(mae),
                max_mae_frame_1based=1+int(np.argmax(mae)),
                psnr_db=10*math.log10(255**2/np.mean(mse)) if any(mse) else None)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    parser.add_argument('candidate', type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.reference, args.candidate), indent=2))

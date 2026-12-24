"""Compare all decoded head views and check v1.0 state identity independently."""
import argparse
from contextlib import contextmanager, ExitStack
import csv
import hashlib
import json
import subprocess

import cv2
import numpy as np
from PIL import Image

from capture23.regression import compare_states
from .compare import (SIM, ROOT, FF, CAPTURE, SOURCES, NAMES, OUT, MOVIE, W, H,
                      TW, TH, BAR, N, FPS, metadata)


DYNAMIC = SIM/'work/photo/dynamic.npy'
KEYS = (0,420,510,605,741,1082,1398,1550,1728,2032)
# Git tag v1.0. Check the motion code even when reviewing an exported archive.
MOTION = {
    'motion.py': 'c6bff0e7f5e890c89aebbba18c0045a592612a4bd383874051bbeba26b76ee41',
    'physics.py': '45fbfe8d98e91099abd5d6ad4301c0e198f090266d8803e480fb55ea7c4e3776',
    'capture23/registration.py': '07aa01a69e5cd2b843acb7f104fa3d1f1f211245c8d151fee9277382a45a08a1',
    'capture23/retarget.py': '2cb391656f377d088824bda6fd1ebda23ec69d2b171c8a4b8610df527cb8cdc6',
    'capture23/solve.py': '07c3cb926a51482abc85971df6d1081a673ae7823cd476b949999d31d5af0529',
}
# Optional recording hooks leave the default engine unchanged. Keep the
# v1.0 hash above and report the precise revision separately from motion.
PACE_ENGINE = '665c5f7c93132f8695d22d00e7b5e6dc25ef71cc4e8db6d0dcb655385e298f9c'
RECORD_REVISIONS = {
    PACE_ENGINE: 'fbc6a48 (PACE-RSR shared integration and joint limits)',
    '6db7b83031fd4f1113b326417381fbd9c6944ec25896d035805e93016116fa2a':
        'cf8078f (optional contact observer)',
    'da11388ebf7e6ea05daba3c1f081b8c864ff6e126811d3534e7842ab3ba299f2':
        'optional contact observer and rollout engine',
}


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def identity(strict):
    with np.load(CAPTURE/'capture.npz', allow_pickle=False) as arrays:
        check=compare_states(arrays, True)
    if check['checked_arrays']!=check['byte_identical_arrays']:
        raise ValueError('Motion differs from v1.0. Restore the published capture state arrays.')
    reference=json.loads((ROOT/'config/reference.json').read_text())['six-view']
    expected={SIM/name:sha for name,sha in MOTION.items()}
    # The PACE-RSR port moved reset, step and both projections out of the
    # scene. Check the imported modules too when accepting that revision.
    if digest(SIM/'physics.py') == PACE_ENGINE:
        shared = ROOT.parents[2]/'foundation/physics'
        expected.update({
            shared/'__init__.py': 'cc9f91bb846ea0e61a455dd798d98bd0e33e127a5df343daf648bcd6b3d80389',
            shared/'limits.py': '60087508fe5c8a27d2ee6b005930c7ded97d681f373106c85f85cc5ee1041061',
            shared/'mujoco.py': '55d548afa9aaf23260936c7c48b55583383540298ff161ad16fa4ab3b36030a8',
        })
    expected[SIM/'dec23.xml']=reference['dec23.xml']
    expected[CAPTURE/'capture.npz']=reference['capture.npz']
    expected[SOURCES[1]]=reference['head.mp4']
    input_hashes={file:sha for sha,file in (line.split(None,1) for line in
                  (ROOT/'config/inputs.sha256').read_text().splitlines())}
    real_key='data/dec23/videos/observation.images.head/chunk-000/file-000.mp4'
    expected[SOURCES[0]]=input_hashes[real_key]
    actual={p:digest(p) for p in expected}
    for path,wanted in expected.items():
        if path == SIM/'physics.py' and actual[path] in RECORD_REVISIONS:
            check['physics_revision']=RECORD_REVISIONS[actual[path]]
            continue
        if actual[path]!=wanted and (strict or path not in (CAPTURE/'capture.npz', SOURCES[1])):
            raise ValueError(f'v1.0 reference mismatch for {path}')
    check['files']={(real_key if p==SOURCES[0] else str(p.relative_to(ROOT, walk_up=True))):
                    {'sha256':actual[p],'match':actual[p]==sha} for p,sha in expected.items()}
    return check


@contextmanager
def decoder(path):
    # FFmpeg's native RGB conversion respects BT.709 on renders and treats the
    # untagged 480p camera capture as BT.601, matching the composition inputs.
    args=[str(FF/'ffmpeg'),'-v','error','-xerror','-threads','2','-i',str(path),
          '-an','-filter_threads','1','-fps_mode','passthrough','-pix_fmt','rgb24','-f','rawvideo','pipe:1']
    with subprocess.Popen(args, stdout=subprocess.PIPE) as proc:
        try:
            yield proc.stdout
            extra=proc.stdout.read(1)
            if extra or proc.wait():
                raise ValueError(f'Unexpected video duration or decode failure in {path}')
        finally:
            if proc.poll() is None:
                proc.terminate()


def read(stream,i,w,h):
    data=stream.read(w*h*3)
    if len(data)!=w*h*3:
        raise EOFError(f'Stream ended early at frame index {i}')
    return np.frombuffer(data,np.uint8).reshape(h,w,3)


def compare_frames(paths, masks, out):
    """Accumulate absolute grayscale differences over pixels, not over frame means."""
    mask_bits=np.load(masks,allow_pickle=False,mmap_mode='r')
    if mask_bits.dtype!=np.uint8 or mask_bits.shape!=(N,TH,TW//8):
        raise ValueError('Expected np.packbits(dynamic_mask, axis=1) per frame')
    disk=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7))
    fields=('full','workspace','dynamic','steel_first_511')
    sums=np.zeros((N,len(fields),2),np.float64)
    counts=np.zeros((N,len(fields)),np.int64)
    tiles=np.empty((N,3))
    temporal=np.zeros((3,2),np.int64)
    previous=None
    stills=out/'frames'
    stills.mkdir(exist_ok=True,parents=True)
    with ExitStack() as stack:
        decoders=[stack.enter_context(decoder(p)) for p in paths]
        for i in range(N):
            sources=[read(s,i,TW,TH) for s in decoders[:3]]
            film=read(decoders[3],i,W,H)
            gray=[cv2.cvtColor(src,cv2.COLOR_RGB2GRAY) for src in sources]
            for j,src in enumerate(sources):
                tile=film[BAR:BAR+TH,j*TW:(j+1)*TW]
                tiles[i,j]=cv2.norm(src,tile,cv2.NORM_L1)/src.size
                if previous is not None:
                    # Compare high-change pixels to the same and adjacent source
                    # frame so a one-frame offset cannot hide in stationary areas.
                    prev_src,prev_film=previous
                    change=cv2.compare(cv2.absdiff(gray[j],prev_src[j]),16,cv2.CMP_GT)
                    if cv2.countNonZero(change)>=128:
                        current=cv2.cvtColor(tile,cv2.COLOR_RGB2GRAY)
                        last=cv2.cvtColor(prev_film[BAR:BAR+TH,j*TW:(j+1)*TW],cv2.COLOR_RGB2GRAY)
                        for k,(sample,a,b) in enumerate(((current,gray[j],prev_src[j]),
                                                        (last,prev_src[j],gray[j]))):
                            if cv2.norm(sample,a,cv2.NORM_L1,change)>=cv2.norm(sample,b,cv2.NORM_L1,change):
                                raise ValueError(f'Out of sync in column {j+1} at boundary {i}/{i+1}')
                            temporal[j,k]+=1
            previous=gray,film
            dynamic=cv2.erode(np.unpackbits(mask_bits[i],axis=1),disk,
                              borderType=cv2.BORDER_CONSTANT,borderValue=0)
            counts[i]=(TW*TH,590*177,cv2.countNonZero(dynamic),190*80 if i<=510 else 0)
            for j,sim in enumerate(gray[1:]):
                delta=cv2.absdiff(sim,gray[0])
                sums[i,0,j]=cv2.sumElems(delta)[0]
                sums[i,1,j]=cv2.sumElems(delta[235:412,35:625])[0]
                sums[i,2,j]=cv2.norm(delta,cv2.NORM_L1,dynamic)
                if i<=510:
                    sums[i,3,j]=cv2.sumElems(delta[270:350,160:350])[0]
            if i in KEYS:
                Image.fromarray(film).save(stills/f'frame-{i+1:04d}.jpg',quality=97,subsampling=0)
    if np.max(tiles)>=3.0:
        i,j=np.unravel_index(np.argmax(tiles),tiles.shape)
        raise ValueError(f'Column {j+1} at frame {i+1} mismatched the source. RGB MAE {tiles[i,j]:.3f}')
    if not np.any(counts[:,2]):
        raise ValueError('No dynamic foreground found.')
    metrics={}
    for k,field in enumerate(fields):
        pixels=int(counts[:,k].sum())
        before,after=sums[:,k].sum(axis=0)/pixels
        metrics[field]=dict(pixels=pixels,frames=int(np.count_nonzero(counts[:,k])),
                            v1=float(before),optimized=float(after),
                            reduction_percent=float((before-after)/before*100) if before else None)
    with (out/'errors.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['frame_1based','seconds','dynamic_pixels',
                         *[f'{area}_{src}_mae' for area in fields for src in ('v1','optimized')],
                         *[f'{name}_column_rgb_mae' for name in NAMES]])
        for i in range(N):
            writer.writerow([i+1,f'{i/FPS:.6f}',counts[i,2],
                             *[f'{value/num:.5f}' if num else '' for row,num in zip(sums[i],counts[i],strict=True)
                               for value in row],*[f'{v:.5f}' for v in tiles[i]]])
    return dict(fully_decoded=N,source_columns=NAMES,source_frames_checked_per_column=N,
                peak_column_rgb_mae=tiles.max(axis=0).tolist(),
                distinguishable_transitions_checked_both_directions=temporal[:,0].tolist(),
                peak_column_error_frame_1based=(1+tiles.argmax(axis=0)).tolist(),
                saved_frames_1based=[i+1 for i in KEYS if i<N],grayscale_mae=metrics,
                metrics_definition={'signal':'FFmpeg RGB24 + OpenCV RGB2GRAY, 0 to 255',
                                    'weighting':'All pixels in each region, summed over eligible frames',
                                    'workspace_xyxy_exclusive':[35,235,625,412],
                                    'steel_first_511_xyxy_exclusive':[160,270,350,350],
                                    'dynamic':'Rendered arm and carton masks, 3 px ellipse erosion, identical mask for both comparisons'})


def verify(strict=False):
    report={'v1_identity':identity(strict)}
    paths=(*SOURCES,MOVIE)
    report['streams']={key:metadata(path) for key,path in zip((*NAMES,'comparison'),paths,strict=True)}
    report.update(compare_frames(paths,DYNAMIC,OUT))
    report['sha256']={path.name:digest(path) for path in (SOURCES[2],MOVIE,DYNAMIC)}
    (OUT/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print('Verified all three columns and the 13 v1.0 arrays.')
    print(json.dumps(report['grayscale_mae'],indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--strict',action='store_true',help='Also require v1.0 head.mp4 and capture.npz file identity')
    verify(p.parse_args().strict)

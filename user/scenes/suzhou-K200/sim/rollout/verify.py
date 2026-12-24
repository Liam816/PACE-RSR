"""Independent action playback, visible label check and encoded-video validation."""
from contextlib import ExitStack
import json

import cv2
import mujoco as mj
import numpy as np

from build import AJ, DT
from physics import Engine
from photo.engine import Head, sha
from photo.verify import decoder, read
from .control import CENTRE, scene, visual
from .collect import require
from .review import OUT, FPS, WIDTH, HEIGHT, BAR, check_stream


def replay(a):
    with np.load(OUT/'actions_1khz.npz',allow_pickle=False) as action:
        m=scene(int(action['seed']))
        ua,gate=action['ctrl'],action['valves']
        engine=Engine(m,ua)
        np.testing.assert_array_equal(engine.d.qpos,action['initial_qpos'])
    require(len(gate)==len(ua) and len(ua)>a['tick'][-1],'incomplete control sequence')
    pairs=[(m.geom(f'hull_Link{i}_{s}').id,m.geom(f'hull_Link{j}_{s}').id)
           for s in 'LR' for i in range(1,5) for j in range(i+3,8)]
    nearest=10.
    diff=0.
    for k,tick in enumerate(a['tick']):
        while engine.i<tick:
            engine.step(gate[engine.i])
            if engine.i%10==0:
                for g,h in pairs:
                    nearest=min(nearest,mj.mj_geomDistance(m,engine.d,g,h,2.,None))
        diff=max(diff,abs(engine.d.qpos-a['qpos'][k]).max())
    require(nearest>0 and diff<1e-10,'arm clearance or recorded action mismatch')
    np.testing.assert_array_equal(a['ctrl'],ua[a['tick']])
    np.testing.assert_array_equal(a['valves'],gate[a['tick']])
    np.testing.assert_array_equal(a['joint_rad'],a['qpos'][:,AJ])
    np.testing.assert_allclose(a['time'],a['tick']*DT,atol=.000501,rtol=0)
    centre,err=visual(a['qpos'])
    np.testing.assert_allclose(a['center_px'],centre)
    np.testing.assert_allclose(a['angle_error_deg'],err)
    return dict(max_qpos_error=float(diff),link_clearance_mm_sampled_10ms=1000*float(nearest))


def labels(a):
    # Classify actual first-hit pixels with their coordinates on the label
    # mesh. Normal direction alone does not imply that either label is visible.
    cam=Head(a['qpos'])
    dist,idx=cam.depth(-1)
    labels=np.flatnonzero(cam.studio.ids==cam.m.geom('carton_labels').id)
    rows,cols=np.nonzero(np.isin(idx,labels))
    world=cam.eye+cam.direction[rows,cols]*dist[rows,cols,None]
    box=cam.d.body('carton')
    coords=(world-box.xpos)@box.xmat.reshape(3,3)
    x=coords[coords[:,1]>.16,0]
    counts=[int((x<.05).sum()),int((x>.05).sum())]
    ids=[i for i,g in enumerate(cam.studio.ids) if cam.m.geom(g).name.startswith('carton_')]
    y,x=np.nonzero(np.isin(idx,ids))
    center=np.array([(x.min()+x.max())/2,(y.min()+y.max())/2])
    require(min(counts)>300 and np.all(abs(center-CENTRE)<[2,20]),'Final labels occluded or box off-centre')
    return dict(visible_label_pixels=counts,rendered_box_center_px=center.tolist(),
                rendered_error_px=(center-CENTRE).tolist())


def verify():
    with np.load(OUT/'episode.npz',allow_pickle=False) as data:
        a=dict(data)
    n=len(a['time'])
    report=dict(replay=replay(a),final_frame=labels(a))
    clean=OUT/'head.mp4'
    review=OUT/'K200-rollout.mp4'
    check_stream(clean,(640,480),n)
    check_stream(review,(WIDTH,HEIGHT+BAR),n)
    peak=0.
    with ExitStack() as stack:
        streams=[stack.enter_context(decoder(path)) for path in (clean,review)]
        for i in range(n):
            rgb=read(streams[0],i,640,480)
            tile=read(streams[1],i,WIDTH,HEIGHT+BAR)[:HEIGHT]
            same=cv2.resize(tile,(640,480),interpolation=cv2.INTER_AREA)
            peak=max(peak,cv2.norm(rgb,same,cv2.NORM_L1)/rgb.size)
    require(peak<5.,'Review does not match camera stream')
    report.update(decoded_per_video=n,peak_review_rgb_mae=peak,
                  sha256={p.name:sha(p) for p in (clean,review,OUT/'episode.npz',OUT/'actions_1khz.npz')})
    (OUT/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report)


if __name__=='__main__':
    verify()

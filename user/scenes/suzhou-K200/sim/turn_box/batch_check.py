"""Verify frame-to-state correspondence and inspect encoded paper at critical times."""
import argparse
import json
from pathlib import Path
import subprocess
from zipfile import ZipFile, ZIP_STORED

import mujoco as mj
import numpy as np

from constraints.core import require
from photo.engine import sha
from rollout.review import FF, FPS, check_stream
from .batch import OUT, save
from .vision import LABELS, appearance, facing, quad, visibility


def inspect(slot):
    info=json.loads((slot/'summary.json').read_text())
    meta=json.loads((slot/'video.json').read_text())
    for name,digest in meta['sha256'].items():
        require(sha(slot/name)==digest,f'File hash mismatch in {slot}/{name}')
    n=meta['frames']
    check_stream(slot/'head.mp4',(640,480),n)
    with np.load(slot/'trajectory.npz') as raw, np.load(slot/'observations.npz') as obs:
        ticks=np.arange(n)*round(1/info['dt'])//FPS
        np.testing.assert_array_equal(ticks,obs['tick'])
        np.testing.assert_array_equal(np.arange(n)/FPS,obs['pts'])
        for key in set(obs.files)-{'pts','tick'}:
            np.testing.assert_array_equal(obs[key],raw[key][ticks],err_msg=key)
        q=obs['qpos']
    result=dict(seed=info['seed'],frames=n,observations_aligned=True,label_samples=[])
    if not info['complete']:
        return result
    trace=json.loads((slot/'detection.json').read_text())
    steps=[r['step'] for r in trace[-3:]]+[info['events']['off_i'],info['samples']-1]
    indices=[int(np.argmin(abs(ticks-step))) for step in steps]
    select='+'.join(f'eq(n,{i})' for i in indices)
    frames=subprocess.check_output([str(FF/'ffmpeg'),'-v','error','-xerror','-threads','2',
        '-i',str(slot/'head.mp4'),'-vf',f"select='{select}'",'-fps_mode','passthrough',
        '-pix_fmt','rgb24','-f','rawvideo','pipe:1'])
    model=mj.MjModel.from_xml_path(str(slot/'scene.xml'))
    d=mj.MjData(model)
    label=next(item for item in LABELS if item['code']==info['label'])
    for rgb,i,step in zip(np.frombuffer(frames,np.uint8).reshape(-1,480,640,3),indices,steps,strict=True):
        d.qpos[:]=q[i]
        mj.mj_forward(model,d)
        paper,contrast=appearance(rgb,quad(d,label))
        fraction=visibility(model,d,label)
        angle=facing(d,label)
        result['label_samples'].append(dict(frame=i,tick=ticks[i],event_tick=step,
            paper=paper,contrast=contrast,visible=fraction,error_deg=angle,
            rgb_pass=bool(paper>=.20 and contrast>=35. and fraction>=.70)))
    # This is an independent check on the nearest 30 Hz frames. The 25 Hz
    # controller has already made its decision. Never override that outcome.
    return result


def check(folder,package):
    rows=[]
    for i in range(1,10):
        row=inspect(folder/f'{i:02d}')
        rows.append(row)
        print(i,row['frames'],[s['rgb_pass'] for s in row['label_samples']],flush=True)
    save(folder/'observations-check.json',rows)
    if not package:
        return
    grid=json.loads((folder/'mosaic-check.json').read_text())
    replay=json.loads((folder/'replay.json').read_text())
    for r,g,t in zip(rows,grid['cells'],replay,strict=True):
        require(r['frames']==g['frames'] and r['seed']==t['seed']==g['seed']
                and g['success']==t['success'],'grid mismatch')
    # Use the scene.xml assetdir layout on extraction at the repository root.
    dest=folder/'K200-nine-data.zip'
    temp=dest.with_suffix('.tmp')
    with ZipFile(temp,'w',compression=ZIP_STORED) as z:
        for f in sorted(folder.rglob('*')):
            if f.is_file() and f not in (dest,temp) and not f.name.startswith('.'):
                z.write(f,Path('sim/results')/folder.name/f.relative_to(folder))
    with ZipFile(temp) as z:
        require(z.testzip() is None,'archive CRC mismatch')
    temp.replace(dest)
    print('Verified',dest,sha(dest))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',nargs='?',type=Path,default=OUT)
    p.add_argument('--package',action='store_true')
    args=p.parse_args()
    check(args.folder,args.package)

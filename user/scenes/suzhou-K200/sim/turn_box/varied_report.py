"""Offline comparison of wrist timing and actual individual seals across batches."""
import argparse
import json
from pathlib import Path

import numpy as np
from build import AJ


def collect(folder):
    batch=json.loads((folder/'batch.json').read_text())
    rows=[]
    for i,r in enumerate(batch['trials'],1):
        ev=r['events']
        line={k:r[k] for k in ('seed','success','cups','j5_delta','rotation','grip_offset_mm',
            'alignment_error_deg','sealed_before_draw_s','compression_mm','valve_s','failures',
            'held_turn_deg','passive_turn_deg','tcp_y_at_30deg_mm','max_outward_mm')}
        line.update(mode=r['motion']['entry'],start=[r['start'][k] for k in ('x','y','phi')])
        with np.load(folder/f'{i:02d}'/'trajectory.npz') as saved:
            q=saved['qpos']
            on=min(ev.get('on_i',0),len(q)-1)
            ids=np.arange(on,min(on+8000,len(q)),40)
            draw=min(ev.get('pull_i',0),len(q)-1)
            masks=saved['sealed'][:,1]
            line['mask']=masks[draw].astype(int).tolist()
            yaw=saved['yaw']
            line['curve']=np.stack([np.rad2deg(q[ids,AJ[11]]-q[on,AJ[11]]),
                yaw[ids]-yaw[on],1000*(q[ids,-6]-q[on,-6]),masks[ids].sum(1)],axis=1).round(3).tolist()
        rows.append(line)
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folders',type=Path,nargs='+')
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    groups=[collect(folder) for folder in args.folders]
    html=Path(__file__).with_name('varied_report.html').read_text()
    args.out.write_text(html.replace('__BATCHES__',json.dumps(groups,allow_nan=False).replace('<','\\u003c')))


if __name__=='__main__':
    main()

"""Check saved actions against physics, including rejected attempts. Never resample."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from constraints.core import ContactLog, Episode, require, Violation
from constraints.turn_box import TurnBox
from physics import record
from .batch import OUT, sample, save
from .run import visual_check
from .task import Start
from .adaptive import plan_grip


def check_trial(folder, info, rules, adaptive=False):
    require(info==json.loads((folder/'summary.json').read_text()),'summary mismatch')
    require(asdict(sample(info['seed'],rules))==info['start'],'seed mismatch')
    m=mj.MjModel.from_xml_path(str(folder/'scene.xml'))
    with np.load(folder/'trajectory.npz',allow_pickle=False) as a:
        events={name:int(a[name]) for name in a.files if name.endswith('_i')}
        require(events==info['events'] and int(a['seed'])==info['seed'] and
                str(a['label_code'])==(info['label'] or '') and
                bool(a['stage_complete'])==info['complete'],'metadata mismatch')
        cmd=a['ctrl']
        require(len(cmd)==info['samples'],'duration mismatch')
        if adaptive and info['complete']:
            plan,_,_,prefix=plan_grip(m,Start(**info['start']))
            require(asdict(plan)==json.loads((folder/'plan_adaptive.json').read_text()),
                    'saved plan differs from geometry-based choice')
            # Sample zero is the archived reset command, possibly rounded by MJCF.
            end=events['lock_i']
            np.testing.assert_allclose(cmd[1:end],prefix[1:end],rtol=0,atol=1e-10)
        log=ContactLog(m,len(cmd))
        data=record(m,cmd,valve_commands=a['valves'],observe=log,verbose=False)
        data.update(log.data)
        extra=data.pop('unexpected')
        require(len(extra)==len(info['unexpected']),'collision record mismatch')
        for key,value in data.items():
            np.testing.assert_allclose(value,a[key],atol=1e-9,rtol=0,err_msg=key)
        error=float(np.max(np.abs(data['qpos']-a['qpos'])))
    data['unexpected']=extra
    failed=[]
    if info['complete']:
        for check in rules.rules().checks:
            try:
                check(Episode(m,data,events))
            except Violation as exc:
                failed.append([check.__name__,str(exc)])
        try:
            visual_check(m,data['qpos'],events,info['label'])
        except Violation as exc:
            failed.append(['camera',str(exc)])
        require(failed==[[e['check'],e['detail']] for e in info['errors']],'constraint mismatch')
        trace=json.loads((folder/'detection.json').read_text())
        require(len(trace)>=3 and trace[-1]['step']==events['lock_i'] and
                all(r['match']==info['label'] for r in trace[-3:]),'lock mismatch')
    else:
        require(info['errors'] and (folder/'failure.txt').exists(),'missing failure record')
    require(info['success']==(info['complete'] and not failed),'decision mismatch')
    return dict(seed=info['seed'],samples=len(cmd),fields=len(data)-1,
                mode='reset' if len(cmd)==1 else 'replay',max_qpos_error=error,
                success=info['success'],reproduced_violations=failed)


def verify(folder):
    batch=json.loads((folder/'batch.json').read_text())
    rows=batch['trials']
    require([i['seed'] for i in rows]==list(range(batch['seeds'][0],batch['seeds'][0]+9))==
            batch['seeds'],'not nine consecutive seeds')
    require(sum(i['success'] for i in rows)==batch['successes'],'inconsistent successes')
    checks=[]
    for i,info in enumerate(rows,1):
        test=check_trial(folder/f'{i:02d}',info,TurnBox(),batch.get('adaptive',False))
        checks.append(test)
        print(i,test['samples'],test['max_qpos_error'],test['reproduced_violations'],flush=True)
    save(folder/'replay.json',checks)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',nargs='?',type=Path,default=OUT)
    verify(p.parse_args().folder)

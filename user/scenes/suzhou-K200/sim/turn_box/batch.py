"""Nine consecutive seeded trials. Archive every attempt, including planning failures."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import traceback
import zipfile

import mujoco as mj
import numpy as np

from build import D, DT, DEFORM, START_Y
from constraints.core import ContactLog, Episode, require
from constraints.turn_box import TurnBox
from physics import record
from preferences import add_arm_paths_option, write_arm_paths
from . import arms
from .controller import Policy
from .run import visual_check
from .task import Start, prepare
from .vision import LABELS, bounds, facing, visibility

OUT=D/'results/batch9'
SPREAD=np.array([32.,50.,10.])
FIRST=20261224


def sample(seed,rules):
    rng=np.random.default_rng(seed)
    dx,dy,a=rng.uniform(-SPREAD,SPREAD)
    return Start(1.357+dx/1000,START_Y-.047+dy/1000,-90+a,
                 int(rng.integers(2)),rng.uniform(*rules.initial_flip_deg))


def save(path,obj):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False,
                              default=lambda x:x.item() if isinstance(x,np.generic) else x.tolist())+'\n')
    tmp.replace(path)


def archive(folder,data):
    tmp=folder/'trajectory.tmp'
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for k,v in data.items():
            with z.open(k+'.npy','w',force_zip64=True) as f:
                np.lib.format.write_array(f,np.asarray(v),allow_pickle=False)
    tmp.replace(folder/'trajectory.npz')


def classify(msg):
    for key,title in [
        ('outward motion','向外回移超限'),('joint limit','关节超限'),
        ('lost side grip','吸持失效'),('box dragged','剥离带动箱体'),
        ('final yaw','终态角度超限'),('unexpected contact','非预期碰撞'),
        ('contact with lid','触及上下边'),('both hands','双手接触'),
        ('Collision in','部件间距不足'),('carton tilted','倾角或支撑异常'),
        ('not facing','标签朝向或可见度'),('to centre','水平居中超限'),
        ('No label confirmed','标签未确认'),('early alignment','提前触发'),
        ('overhang','超出桌沿'),('must bring','未向内移箱'),
        ('progressively','剥离未分排'),('missing residual','残压接触不足')]:
        if key in msg:return title
    return '约束未通过'


def camera(m,q,code):
    d=mj.MjData(m)
    d.qpos[:]=q
    mj.mj_forward(m,d)
    label=next((l for l in LABELS if l['code']==code),None)
    info=dict(center_px=bounds(d).mean(axis=0).tolist())
    if label is not None:
        info.update(label_error_deg=facing(d,label),visible_fraction=visibility(m,d,label))
    return info


def run_one(folder,seed,rules,*,source=None,adaptive=True):
    start=sample(seed,rules)
    initial_ctrl=None
    if source is not None:
        old=json.loads((source/'summary.json').read_text())
        require(old['seed']==seed and old['start']==asdict(start),'original seed or start mismatch')
        start=Start(**old['start'])
        with np.load(source/'trajectory.npz',allow_pickle=False) as a:
            initial_ctrl=a['ctrl'][0].copy()
            initial_q=a['qpos'][0].copy()
            initial_v=a['qvel'][0].copy()
    folder.mkdir()
    m=prepare(start,folder/'scene.xml')
    if source is not None:
        require((folder/'scene.xml').read_bytes()==(source/'scene.xml').read_bytes(),'scene mismatch')
        from physics import Engine
        reset=Engine(m,initial_ctrl[None]).d
        require(reset.qpos.tobytes()==initial_q.tobytes() and
                reset.qvel.tobytes()==initial_v.tobytes(),'reset mismatch')
    errors=[]
    checks={}
    policy=None
    events={}
    phase='grip_plan'
    complete=False
    try:
        policy=Policy(m,start,adaptive=adaptive,initial_ctrl=initial_ctrl)
        if policy.plan is not None:
            save(folder/'plan_adaptive.json',asdict(policy.plan))
        phase='acquire'
        policy.rotate()
        phase='side_plan'
        cmd,valves=policy.finish()
        events=policy.events()
        complete=True
    except (ValueError,RuntimeError) as exc:
        msg=str(exc)
        ik=isinstance(exc,ValueError) and exc.args and isinstance(exc.args[0],tuple)
        if not ik and 'No label confirmed' not in msg and 'Unexpected early alignment' not in msg:
            raise
        errors.append(dict(check=phase,reason='逆解规划失败' if ik else classify(msg),detail=msg))
        (folder/'failure.txt').write_text(traceback.format_exc())
        if policy is None:
            # The planner rejected this pose before the first actuator tick.
            # Retain the real reset state. Do not invent a partial grasp.
            cmd=m.key_ctrl[:1].copy() if initial_ctrl is None else initial_ctrl[None].copy()
            valves=np.zeros((1,2),bool)
        else:
            cmd=policy.cmd[:policy.e.i+1].copy()
            valves=np.zeros((len(cmd),2),bool)
            valves[round(arms.VAC_START/DT):getattr(policy,'off',len(cmd)),1]=True
            events={k+'_i':int(getattr(policy,k)) for k in ('lock','off','push') if hasattr(policy,k)}
    trace=[] if policy is None else policy.detector.trace
    code=None if policy is None else policy.detector.code
    save(folder/'detection.json',trace)
    obs=ContactLog(m,len(cmd))
    data=record(m,cmd,valve_commands=valves,observe=obs,verbose=False)
    data.update(obs.data)
    q=data['qpos']
    extra=[dict(pair=list(pair),interval_and_min_distance=hit) for pair,hit in data['unexpected'].items()]
    archive(folder,{k:v for k,v in data.items() if k!='unexpected'} | events |
            dict(seed=seed,label_code=code or '',stage_complete=complete))
    if policy is not None:
        for tick,ref in policy.checkpoints.items():
            require(abs(q[tick]-ref).max()<1e-8,'controller replay mismatch')
        require(abs(q[policy.e.i]-policy.e.d.qpos).max()<1e-8,'prefix mismatch')
    if complete:
        episode=Episode(m,data,events)
        for check in rules.rules().checks:
            try:
                checks[check.__name__]=check(episode)
            except ValueError as exc:
                errors.append(dict(check=check.__name__,reason=classify(str(exc)),detail=str(exc)))
        try:
            checks['camera']=visual_check(m,q,events,code)
        except ValueError as exc:
            errors.append(dict(check='camera',reason=classify(str(exc)),detail=str(exc)))
    x=q[:,-7]
    rebound=x-np.minimum.accumulate(x)
    tick=int(np.argmax(rebound))
    stats=dict(seed=seed,success=complete and not errors,reason=errors[0]['reason'] if errors else '通过',
        errors=errors,start=asdict(start),initial_yaw_deg=start.phi+180*start.flip,
        limits=asdict(rules),duration_s=(len(cmd)-1)*DT,dt=DT,events=events,label=code,checks=checks,
        complete=complete,unexpected=extra,final=camera(m,q[-1],code),
        peak_seals=int(data['sealed'][:,1].sum(axis=1).max()),
        final_yaw_deg=float((data['yaw'][-1]%180)-90),max_tilt_deg=data['tilt'].max(),
        max_outward_mm=1000*rebound[tick],outward_step=tick,
        approach_mm=1000*(x[0]-x[-1]),samples=len(cmd))
    save(folder/'summary.json',stats)
    return stats


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',nargs='?',type=Path,default=OUT)
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--first',type=int,default=FIRST)
    group.add_argument('--from-batch',type=Path,help='Use the saved starting states of all nine trials')
    parser.add_argument('--fixed',action='store_true',help='Reproduce the original fixed grab')
    add_arm_paths_option(parser)
    args=parser.parse_args()
    require(DEFORM,'Elastic cups required')
    folder=args.folder.resolve()
    rules=TurnBox()
    plan=dict(seeds=list(range(args.first,args.first+9)),half_range_mm_mm_deg=SPREAD.tolist(),
              base_xyz_yaw=[1.357,START_Y-.047,-90.],limits=asdict(rules))
    if args.from_batch:
        previous=json.loads((args.from_batch/'batch.json').read_text())
        require(previous['attempts']==9 and len(previous['trials'])==9,'expected nine saved inputs')
        require(previous['limits']==json.loads(json.dumps(asdict(rules))),'limits changed')
        plan.update({k:previous[k] for k in ('seeds','half_range_mm_mm_deg','base_xyz_yaw')})
        plan['starts']=[r['start'] for r in previous['trials']]
    plan['adaptive']=not args.fixed
    folder.mkdir(parents=True,exist_ok=False)
    save(folder/'plan.json',plan)
    rows=[]
    for i,seed in enumerate(plan['seeds'],1):
        print('Starting',i,seed,flush=True)
        source=args.from_batch/f'{i:02d}' if args.from_batch else None
        row=run_one(folder/f'{i:02d}',seed,rules,source=source,adaptive=not args.fixed)
        print(i,row['reason'],row['duration_s'],row['errors'],flush=True)
        rows.append(row)
    success=sum(int(r['success']) for r in rows)
    save(folder/'batch.json',dict(**plan,attempts=len(rows),successes=success,
                                 rate=success/len(rows),trials=rows))
    write_arm_paths(args, folder)
    print('Passed',success,'/',len(rows))

if __name__=='__main__':
    main()

"""Collect consecutive 15 kg demonstrations, including every failed attempt."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import secrets
import time

import cv2
import mujoco as mj
import numpy as np

from build import AJ, D, DT
from turn_box import dynamics
from preferences import (add_arm_paths_option, add_kvdb_option, final_alignment, prepare_head,
                         wants_kvdb, write_arm_paths)
from constraints.core import Episode, require
from constraints.turn_box import (TABLE_RESERVE_M, MAX_OVERHANG_M, TurnBox,
                                  deck_bounds, deck_margins, transport)
from .setups import Setup, draw, mixed_layout, check_layout
from .approach_check import check_approach
from . import heavy, parcel, vision
from .batch import archive, save
from .record import record
from .varied import Policy, prepare, sample


def corrections(ev):
    if 'corner_i' in ev and ev.get('peel_end_i',float('inf')) < ev['push_i']:
        yield 0,ev['push_i'],ev['corner_i']
    if 'repush_i' in ev:
        yield 1,ev['relay_i'],ev['repush_i']
    if 'recorner_i' in ev:
        yield 0,ev['repush_i'],ev['recorner_i']
    # A wrist trim can deliberately move the contact tangentially. Only
    # credit the commanded adjustment windows; actual touch and zero vacuum
    # are still required below. Uncommanded outward drift remains bounded.
    trace = ev.get('feedback', [])
    for a,b in zip(trace,trace[1:]):
        if a['mode']=='trim' and a.get('wrist_deg') and b['tick']>a['tick']:
            yield 'LR'.index(a['hand']),a['tick'],b['tick']


def correction(a, ev):
    """Account only for +X increments during deliberate unpowered strokes.

    ContactLog[i] describes the step q[i] -> q[i+1]. Removing individual
    increments retains the original tolerance across every gap in contact.
    """
    x = a['qpos'][:,-7]
    dx = np.diff(x)
    active = np.zeros(len(dx), bool)
    for hand,i,j in corrections(ev):
        active[i:j] = a['touch'][i:j,hand] & ~a['touch'][i:j,1-hand]
    active &= (~a['valves'][:-1].any(1) & ~a['sealed'][:-1].any(axis=(1,2)))
    controlled = np.where(active, np.maximum(dx,0.), 0.)
    residual = x-np.r_[0.,np.cumsum(controlled)]
    return residual, controlled


@dataclass(frozen=True)
class SingleLabel(TurnBox):
    setup: Setup = Setup()

    @property
    def target_yaw_deg(self):
        return 270. if self.setup.label[1]=='X' else 180.

    def approach(self, episode):
        ev = episode.events
        checks = {key: check_approach(episode.model,episode.data['qpos'],ev[key])
                  for key in ('relay_i','square_i') if key in ev}
        if 'recovery_i' in ev:
            checks['recovery_i'] = check_approach(episode.model,episode.data['qpos'],
                ev['recovery_i'],hand='LR'[ev['strokes'][-1]['hand']])
        return checks

    def travel(self, a, e):
        residual, controlled = correction(a, e)
        strokes=[1000*controlled[i:j].sum() for _,i,j in corrections(e)]
        require(all(v<=60. for v in strokes), "excessive table correction")
        require(controlled.max() <= .10*DT, "table correction too fast")
        return dict(max_outward_mm=transport(residual,self.rebound_tolerance_m),
                    correction_mm=1000*controlled.sum(),
                    correction_strokes_mm=strokes,
                    correction_max_speed_mm_s=1000*controlled.max()/DT)

    def check_alignment(self, q, alignment):
        dy,yaw=parcel.alignment_error(q,self.setup.label)
        require(alignment.accepts(dy,yaw),
                f"label {self.setup.label} alignment error {dy*1000:.2f} mm, {yaw:.3f} deg")
        return dict(final_yaw_deg=yaw,center_error_mm=1000*dy)

    def final_pose(self, episode):
        return self.check_alignment(episode.data['qpos'][-1],final_alignment(episode.events))

    def carton(self, episode):
        result = super().carton(episode)
        require(result["minimum_margin_mm"] >= 1000*TABLE_RESERVE_M,
                "insufficient deck reserve during turn")
        return result

    def loaded(self,episode):
        m,a,ev=episode.model,episode.data,episode.events
        dynamics.describe(m)
        start,stop=ev["pull_i"],ev["off_i"]
        masks=a["sealed"][start-160:stop,1]
        require(masks.sum(1).min()>=heavy.MIN_SEALS,"insufficient continuous seal")
        require(all(masks[:,r].any(1).all() for r in
                    (slice(0,5),slice(5,9),slice(9,14))),"unused cup row")
        require(a["yaw"][stop]-a["yaw"][start]>55.,"insufficient powered turn")
        require(a["yaw"][-1]-a["yaw"][stop]>60.,"no face change after vent")
        require(stop<ev["push_i"]<ev["corner_i"]<ev["square_i"]<
                ev["lock_i"]<ev["return_start_i"],"invalid handover sequence")
        stages=[("push_i",0),("corner_i",0)]
        if self.setup.opposite:
            stages.extend([("relay_i",1),("repush_i",0),("recorner_i",0)])
        stages.extend([("square_i",1),("return_i",None)])
        if 'feedback' in ev:
            from .feedback import validate
            require(validate(ev, a["touch"]), "invalid feedback history")
            stages=[(s['stage'],s['hand']) for s in ev['strokes']]+[('return_i',None)]
        for (begin,hand),(end,_) in zip(stages,stages[1:]):
            require(ev[begin]<ev[end],"invalid handover")
            touch=a["touch"][ev[begin]:ev[end]]
            require(touch[:,hand].any() and not touch[:,1-hand].any(),"missing side contact")
        return dict(min_seals=int(masks.sum(1).min()),max_seals=int(masks.sum(1).max()),
                    sealed_indices_at_draw=np.flatnonzero(a["sealed"][start,1]))

    def optical(self,episode):
        m,a,ev=episode.model,episode.data,episode.events
        d=mj.MjData(m)
        label=parcel.label(self.setup.label)
        alignment=final_alignment(ev)
        result={}
        lock=ev["lock_i"]
        first=lock-(vision.REQUIRED-1)*vision.FRAME_STEPS
        require(first>=ev["square_i"] and lock<len(a["qpos"]), "invalid confirmation window")
        checks=[("pickup",ev["pull_i"])]
        checks.extend((f"confirm_{j}",i) for j,i in enumerate(range(first,lock,vision.FRAME_STEPS),1))
        checks.extend([("confirmed",lock),("final",-1)])
        for name,i in checks:
            d.qpos[:]=a["qpos"][i]
            mj.mj_forward(m,d)
            angle=vision.facing(d,label)
            center=parcel.bounds(d,self.setup.label).mean(0)
            visible=vision.visibility(m,d,label)
            if name=="pickup":
                normal=d.body("suction_R").xmat.reshape(3,3)[:,0]
                R=d.body("carton").xmat.reshape(3,3)
                local=-(R.T@normal)
                face=max(parcel.FACES,key=lambda k: local@parcel.FACES[k][1])
                require(face==self.setup.grip and face!=self.setup.label and
                        local@parcel.FACES[face][1]>.995,"incorrect grip panel")
                # Confirm the face independently from each sealed lip position.
                ids=np.flatnonzero(a["sealed"][i,1])
                lips=np.array([d.geom(f"cup_R_{j:02d}").xpos for j in ids])
                uv=(lips-d.body("carton").xpos)@R
                require(np.all(uv@parcel.FACES[face][1] > .12),"seal on wrong panel")
                result["observed_grip"]=face
            else:
                self.check_alignment(d.qpos,alignment)
                uv=vision.quad(d,label)
                require(abs(angle)<90. and visible>=.7 and np.all((uv>=0)&(uv<=[639,479])),
                        "target label hidden or outside head frame")
            result[name]=dict(error_deg=angle,center_px=center,visible=visible)
        return result


def measured(m,a,ev,setup=Setup()):
    # State measurements, not the nominal sampled targets.
    n=len(a['time'])
    def tick(key):
        return min(n-1,ev.get(key,n-1))
    on,pull,off=map(tick,('on_i','pull_i','off_i'))
    q=a['qpos']
    yaw=a['yaw']
    seal=a['sealed'][:,1]
    cups=seal.sum(1)
    wrist=np.degrees(q[:,AJ[11]])
    normal=a['right_normal']
    heading=np.rad2deg(np.unwrap(np.arctan2(normal[:,1],normal[:,0])))
    pad=a['pads'][:,1,:2]
    def first(mask):
        indices=np.flatnonzero(mask)
        return int(indices[0]) if len(indices) else n-1
    contact=first(a['touch'][:,1])
    sealed=first(cups>=heavy.MIN_SEALS)
    turns=np.flatnonzero(heading[on:off]-heading[on]>=30.)
    mid=on+int(turns[0]) if len(turns) else off
    def tcp_y(i):
        d=mj.MjData(m)
        d.qpos[:]=q[i]
        mj.mj_kinematics(m,d)
        return d.body("TCP_Link_R").xpos[1]
    radians=np.deg2rad(yaw[pull]-90.+setup.grip_heading_offset)
    offset=(pad[pull]-q[pull,-7:-5])@np.array([-np.sin(radians),np.cos(radians)])
    x=q[:,-7]
    residual, controlled = correction(a, ev)
    return dict(cups=int(cups[pull]),j5_delta=wrist[off]-wrist[on],
                j5_draw_deg=wrist[off]-wrist[pull],rotation=yaw[-1]-yaw[0],
                held_turn_deg=yaw[off]-yaw[pull],passive_turn_deg=yaw[-1]-yaw[off],
                first_contact_s=contact*DT,seal_s=sealed*DT,draw_s=pull*DT,
                sealed_before_draw_s=(pull-sealed)*DT,
                grip_offset_mm=1000*offset,alignment_error_deg=(heading[contact]+90-yaw[contact]-setup.grip_heading_offset+180)%360-180,
                compression_mm=1000*a['compression'][pull,1].max(),
                pad_y_at_30deg_mm=1000*(pad[mid,1]-pad[on,1]) if len(turns) else None,
                tcp_y_at_30deg_mm=1000*(tcp_y(mid)-tcp_y(on)) if len(turns) else None,
                valve_s=(off-on)*DT,box_at_draw=q[pull,-7:-4],
                raw_forward_mm=1000*(x-np.minimum.accumulate(x)).max(),
                correction_mm=1000*controlled.sum(),
                max_outward_mm=1000*(residual-np.minimum.accumulate(residual)).max())


def trial(args, *, physics_seed=None):
    folder,seed,pose_seed,entry,setup=args
    cv2.setNumThreads(1)
    folder.mkdir(parents=True)
    start,s=draw(seed,setup) if setup.variant>=0 else sample(seed,pose_seed,entry)
    info=dict(seed=seed,pose_seed=pose_seed,start=asdict(start),motion=asdict(s),
              label_face=setup.label,grip_face=setup.grip,
              route=setup.route,setup=asdict(setup),dt=DT,checks={},failures=[])
    m=prepare(start,folder/'scene.xml',setup.label,physics_seed=physics_seed)
    info.update(dynamics.metadata(m))
    print(folder.name,"seed",seed,flush=True)
    try:
        policy=Policy(m,start,s,setup)
    except ValueError as exc:
        # No command was executed. Retain the initial observation for the grid.
        info['failures'].append('planning: '+str(exc))
        ev={}
        cmd=np.tile(m.key_ctrl[0],(101,1))
        valves=np.zeros((len(cmd),2),bool)
    else:
        cmd,valves=policy.finish()
        ev=policy.events
        info['planned_motion']=asdict(policy.plan)
        info['transitions']=policy.transitions
        save(folder/'detection.json',policy.detect.trace)
        if policy.failure:
            info['failures'].append(policy.failure)
        print(folder.name,"stages",policy.transitions,flush=True)
    a,e=record(m,cmd,valves)
    info.update(measured(m,a,ev,setup),events=ev,duration_s=a['time'][-1],samples=len(cmd),
                peak_tension_N=e.peak_tension_N,peak_shear_N=e.peak_shear_N,
                peak_powered_utilization=e.peak_powered_utilization,breaks=e.breaks,
                vented=e.vented,unexpected={str(k):v for k,v in a['unexpected'].items()})
    margins = deck_margins(a['qpos'], *deck_bounds(m))
    np.savez_compressed(folder/'table_margins.npz', margins_m=margins)
    closest = margins.min(axis=1)
    info['table'] = dict(hard_limit_mm=1000*MAX_OVERHANG_M,
                         required_reserve_mm=1000*TABLE_RESERVE_M,
                         minimum_margin_mm=1000*closest.min(),step=int(closest.argmin()),
                         final_margin_mm=1000*closest[-1],max_overhang_mm=max(0.,-1000*closest.min()),
                         outside_steps=int((closest < 0).sum()),
                         edges_mm=dict(zip(('-X','-Y','+X','+Y'),1000*margins.min(axis=0))))
    if e.breaks:
        info['failures'].append("overload")
    if not info['failures']:
        rules=SingleLabel(setup=setup)
        ep=Episode(m,a,ev)
        for check in rules.rules(rules.loaded,rules.optical,rules.approach).checks:
            try:
                info['checks'][check.__name__]=check(ep)
            except ValueError as exc:
                info['failures'].append(check.__name__+': '+str(exc))
        for checkpoint in info['transitions']:
            j=checkpoint['step']
            np.testing.assert_allclose(a['qpos'][j,-7:-5],checkpoint['pose'][:2],atol=1e-9,rtol=0)
    info['success']=not info['failures']
    del a['unexpected']
    save(folder/'summary.json',info)
    archive(folder,a)
    print(folder.name,info['success'],info['failures'],flush=True)
    return info


def replay(folder):
    m=mj.MjModel.from_xml_path(str(folder/'scene.xml'))
    summary = json.loads((folder/'summary.json').read_text())
    if dynamics.describe(m) != summary.get('dynamics'):
        raise ValueError('Replay packing mismatch')
    with np.load(folder/'trajectory.npz') as saved:
        data,e=record(m,saved['ctrl'],saved['valves'])
        for k in saved.files:
            np.testing.assert_allclose(data[k],saved[k],rtol=0,atol=1.e-9,err_msg=k)
        report = dict(samples=len(data['time']),fields=saved.files,
                      max_qpos_error=np.max(abs(data['qpos']-saved['qpos'])))
        ev = summary['events']
        if summary['success'] and 'final_alignment' in ev:
            limits = final_alignment(ev)
            for t in (ev['lock_i'], -1):
                require(limits.accepts(*parcel.alignment_error(data['qpos'][t], summary['label_face'])),
                        'alignment mismatch during replay')
            report['final_alignment'] = limits.snapshot()
        save(folder/'replay.json', report)


def render_head(slot):
    from .batch_render import render
    cv2.setNumThreads(1)
    render(slot)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,help='First motion seed')
    p.add_argument('--setup-seed',type=int,help='Shuffle face assignments independently from motion seeds')
    p.add_argument('--pose-seed',type=int,help='Lock the carton pose across motion seeds')
    p.add_argument('--entry',choices=('diverse','mixed','matched','near','far'))
    p.add_argument('--count',type=int,choices=(1,4,9),default=1)
    p.add_argument('--jobs',type=int,default=1)
    p.add_argument('--output',type=Path)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--film',action='store_true',help='Full 30 Hz head stream and grid')
    mode.add_argument('--preview',action='store_true',help='Review the entire trajectory at 3x')
    mode.add_argument('--data-only',action='store_true',help='Skip review movie. Add --no-kvdb --no-arm-paths for physics only')
    p.add_argument('--verify',action='store_true')
    add_kvdb_option(p)
    add_arm_paths_option(p)
    args=p.parse_args()
    args.kvdb = wants_kvdb(args)
    if args.kvdb:
        from .kvdb import label_python
        label_python()
    if args.kvdb or args.preview or args.film:
        prepare_head()
    if args.entry is None:
        args.entry = 'diverse' if args.pose_seed is None else 'mixed'
    if args.entry=='diverse' and args.pose_seed is not None:
        p.error('A locked pose requires a fixed pickup family')
    if args.setup_seed is not None and args.entry!='diverse':
        p.error('--setup-seed requires --entry diverse')
    if args.jobs<1 or any(n is not None and n<0 for n in (args.seed,args.pose_seed,args.setup_seed)):
        p.error('Use positive jobs and nonnegative seeds.')
    first=args.seed if args.seed is not None else secrets.randbits(32)
    if args.entry=='diverse' and args.seed is None and args.setup_seed is None:
        args.setup_seed=secrets.randbits(32)
    out=args.output or D/'results'/f'varied-{first}-{time.strftime("%Y%m%d-%H%M%S")}'
    if args.verify:
        if not args.output or not (out/'batch.json').is_file():
            p.error('--verify requires --output with an existing batch')
        rows=json.loads((out/'batch.json').read_text())['trials']
        slots=[out/f'{i+1:02d}' for i in range(len(rows))]
        with ProcessPoolExecutor(args.jobs) as pool:
            list(pool.map(replay,slots))
    else:
        if out.exists():
            p.error('Output already exists. Choose a new directory.')
        slots=[out/f'{i+1:02d}' for i in range(args.count)]
        plans=mixed_layout(first,args.count,args.setup_seed) if args.entry=='diverse' else [Setup()]*args.count
        if args.entry=='diverse':
            check_layout([(cfg,draw(first+i,cfg)[0]) for i,cfg in enumerate(plans)])
        tasks=[(slot,first+i,args.pose_seed,args.entry,plans[i]) for i,slot in enumerate(slots)]
        with ProcessPoolExecutor(args.jobs) as pool:
            rows=list(pool.map(trial,tasks))
        passed=sum(r['success'] for r in rows)
        save(out/'batch.json',dict(passed=passed,total=len(rows),first=first,setup_seed=args.setup_seed,trials=rows))
        print('Accepted',passed,'/',len(rows))
    write_arm_paths(args, out)
    if all(r['success'] for r in rows):
        from .setup_audit import audit as audit_setups
        audit_setups(out)
    if args.preview:
        from .preview import preview
        preview(out,len(slots),full_speed=3)
    if args.film:
        from .varied_grid import make
        if len(slots)==9 and all(r.get('setup',{}).get('variant',-1)>=0 and r['success']
                                 for r in rows):
            from .table_audit import audit as audit_table
            audit_table(out,out)
        with ProcessPoolExecutor(min(len(slots),args.jobs)) as pool:
            list(pool.map(render_head,slots))
        if len(slots)>1:
            make(out)
    if args.kvdb:
        from .kvdb_dataset import export
        export(out,D/'results'/'kvdb'/f'marvin_{out.name}_kvdb',render_missing=True)
    print(out)


if __name__=='__main__':
    main()

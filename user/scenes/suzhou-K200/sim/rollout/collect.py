"""Generate one accepted, state-controlled episode and synchronized action tracks."""
import argparse
import json
import numpy as np
from scipy.spatial.transform import Rotation
from build import AJ, ARM, DT, LATERAL, STROKE, TABLE
from capture23.registration import table
from physics import record, Engine
from preferences import add_arm_paths_option, wants_arm_paths
from tables import DEPTH, DECK_LENGTH, LINE_LENGTH
from .control import CENTRE, CORNERS, Controller, SEED, pose, scene, spin, visual
from .review import OUT, FPS


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def collect(seed, *, arm_paths=True):
    c=Controller(scene(seed),debug=True)
    c.take()
    c.turn()
    c.square()
    last=c.eng.i
    c.ctrl[last]=c.q.ravel()
    # Reintegrate from the randomized initial pose with just the valve and
    # actuator commands. Never prescribe subsequent carton or robot poses.
    m=scene(seed)
    a=record(m,c.ctrl[:last+1],valve_commands=c.valves[:last+1],verbose=False)
    q=a['qpos']
    delta=np.max(np.abs(c.states[:last+1]-q))
    require(delta<1.e-10 and np.isfinite(q).all(),'Action replay diverged')
    require(not a['unexpected'],str(a['unexpected']))
    require(not c.d.warning.number.any(),'MuJoCo warning')
    R=Rotation.from_quat(np.roll(q[:,-4:],-1,axis=1)).as_matrix()
    verts=q[:,None,-7:-4]+CORNERS@R.swapaxes(-1,-2)
    x,y,rot=table()
    deck=(verts[:,:,:2]-[x,y])@spin(np.degrees(rot))
    margin=min(DEPTH/2-abs(deck[:,:,0]).max(),DECK_LENGTH/2-deck[:,:,1].max(),
               deck[:,:,1].min()+DECK_LENGTH/2+LINE_LENGTH)
    clearance=verts[:,:,2].min(axis=1)-TABLE
    require(margin>0 and abs(clearance).max()<.0005 and a['tilt'].max()<.25,'Carton support')
    require(a['compression'].max()<=STROKE and np.linalg.norm(a['lateral'],axis=-1).max()<=LATERAL+1e-9,
            'Cup envelope violation')
    require(a['seal_error'].max()<.00025 and not a['sealed'][-1].any(),'Seal failed')
    require(np.max(np.abs(a['qvel'][:,AJ]))<3.1416,'Joint speed limit')
    for u in (q[:,AJ],a['ctrl']):
        require(np.all((u>=m.jnt_range[AJ,0])&(u<=m.jnt_range[AJ,1])),'Joint limit')
    # Control-only ablation up to completion of the first transfer.
    release=next(t for t,name in c.events if name=='关阀卸压')
    off=Engine(scene(seed),a['ctrl'],False)
    off.advance(release)
    no_vac=off.d.qpos[-6]-q[0,-6]
    transfer=q[release,-6]-q[0,-6]
    require(transfer>.70 and abs(no_vac)<.025,'Suction ablation failed')
    times=np.arange(int(np.floor(last*DT*FPS))+1)/FPS
    ticks=np.rint(times/DT).astype(int)
    # A terminal-only sample would have no outgoing action on the 1 kHz grid.
    times=times[ticks<last]
    ticks=ticks[ticks<last]
    starts,names=zip(*c.events)
    phase=np.array(names)[np.searchsorted(starts,ticks,side='right')-1]
    center,error=visual(q[ticks])
    aligned=visual(q[c.aligned])[1]
    ready=next(t for t,name in c.events if name=='双腕换向')
    require(abs(aligned)<.35 and abs(error[-1])<.5 and abs(center[-1,0]-CENTRE[0])<1
            and abs(center[-1,1]-CENTRE[1])<20,'Label or centre outside tolerance')
    require(abs(error[-FPS:]).max()<.5 and np.ptp(center[-FPS:],axis=0).max()<.1,'Unstable finish')
    require(np.all(a['hit'][ready:].max(axis=0)>0) and not a['valves'][ready:].any(),'Passive push failed')
    seals=a['sealed'].sum(axis=2).max(axis=0)
    require(seals.min()>=5,'Insufficient seals')
    cond={k:a[k][ticks] for k in ['qpos','qvel','ctrl','valves','sealed','cup_force','compression','lateral','hit','pads','drive_force']}
    cond.update(time=times,physics_time=ticks*DT,tick=ticks,phase=phase,angle_error_deg=error,
                center_px=center,image_center_px=CENTRE,arm_joint_names=np.array(ARM),
                joint_rad=q[ticks][:,AJ],box_xyz_wxyz=q[ticks,-7:],seed=seed,arm_qpos_indices=AJ)
    summary=dict(seed=seed,fps=FPS,frames=len(times),video_seconds=len(times)/FPS,physics_hz=round(1/DT),
        physics_steps=last,source='MuJoCo state-feedback controller, kinematic targets and free carton',
        initial_xyz_m=q[0,-7:-4].tolist(),initial_yaw_deg=pose(q[0])[1],final_yaw_deg=pose(q[-1])[1],
        final_xyz_m=q[-1,-7:-4].tolist(),turn_deg=a['yaw'][-1]-a['yaw'][0],
        aligned_s=c.aligned*DT,aligned_error_deg=aligned,final_error_deg=error[-1],
        image_center_px=CENTRE.tolist(),final_projected_center_px=center[-1].tolist(),
        before_push_error_px=(visual(q[ready])[0]-CENTRE).tolist(),final_error_px=(center[-1]-CENTRE).tolist(),
        peak_seals_LR=seals.tolist(),peak_compression_mm=1000*a['compression'].max(),
        peak_lateral_mm=1000*np.linalg.norm(a['lateral'],axis=-1).max(),
        transfer_y_m=transfer,transfer_no_vacuum_y_m=no_vac,peak_tilt_deg=a['tilt'].max(),
        min_edge_margin_mm=1000*margin,max_support_error_mm=1000*abs(clearance).max(),
        unexpected_contacts=[],replay_max_qpos_difference=delta,
        max_joint_speed_rad_s=abs(a['qvel'][:,AJ]).max(),events=[dict(start_s=t*DT,phase=k) for t,k in c.events])
    OUT.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(OUT/'episode.npz',**cond)
    np.savez_compressed(OUT/'actions_1khz.npz',initial_qpos=q[0],dt=DT,seed=seed,
                        ctrl=a['ctrl'][:-1],valves=c.valves[:last])
    (OUT/'metrics.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    if arm_paths:
        # Legacy episodes only persist 30 Hz observations. Use all physics states here.
        from arm_paths import measure, write
        write(OUT, [measure(m, a, summary, 1)])
    print('Accepted',len(times),'frames',center[-1],error[-1])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed',type=int,default=SEED)
    add_arm_paths_option(parser)
    args=parser.parse_args()
    collect(args.seed, arm_paths=wants_arm_paths(args))

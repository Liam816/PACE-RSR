"""Measured-boundary replay: arms and carton drive the compliant tool dynamics."""
import json
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation
from scipy.interpolate import CubicSpline
from build import AJ, CJ, SJ, DT, DEFORM, RESULTS, STROKE, LATERAL
from physics import Engine, export_strokes
from .model import XML
from .registration import DIR, N, box, feedback
from .retarget import retarget
from .registration import table, MODELS

OUT=RESULTS/'dec23'
def solve():
    m=mj.MjModel.from_xml_path(str(XML))
    OUT.mkdir(parents=True,exist_ok=True)
    b,R,yaw,pitch=box()
    q=retarget(m,b,R)
    pose=np.zeros((N,m.nq))
    pose[:,AJ]=q
    pose[:,-7:-4]=b
    pose[:,-4:]=np.roll(Rotation.from_matrix(R).as_quat(),1,axis=1)
    data=dict(np.load(DIR/'record.npz'))
    valid=data['observation.suction_valid'].astype(bool)
    valves=data['observation.suction'].astype(bool)
    for i in range(1,N):valves[i,~valid[i]]=valves[i-1,~valid[i]]
    # Use measurement time (not encoded frame index) for contact integration.
    tc=data['observation.camera_time'][:,0]-MODELS['head']['host_read_minus_pose_ms']*.001
    ts=data['observation.source_time'][:,0]
    index=np.rint((tc-tc[0])/DT).astype(int)
    t=np.arange(index[-1]+1)
    compressed=np.zeros((N,2,14))
    shear=np.zeros((N,2,14,2))
    sealed=np.zeros((N,2,14),bool)
    normal=np.zeros((N,2,14))
    min_dist=0.; other={}
    if DEFORM:
        # Prescribe measured generalized coordinates, leaving all 84 cup DOFs free.
        state=CubicSpline(index,pose[:,np.r_[AJ,m.nq-7:m.nq]])(t)
        state[:,-4:]/=np.linalg.norm(state[:,-4:],axis=1,keepdims=True)
        command=state[:,:14]
        gate=valves[np.clip(np.searchsorted(ts,t*DT+tc[0],side='right')-1,0,N-1)]
        jpos=np.r_[AJ,m.nq-7:m.nq]
        jvel=np.r_[AJ,m.nv-6:m.nv]
        seq=np.full(len(t),-1,int);seq[index]=np.arange(N)
        m.dof_armature[jvel]+=1e3
        # Recorded poses are prescribed. Use compliant rim anchors to avoid
        # conflicting hard contacts on the tracked box during venting.
        m.eq_solref[:]=[.003,1.]
        m.eq_solimp[:,:3]=[.91,.975,.001]
        # The table supports the measured carton. Omit the redundant dynamic
        # box/table pair only, retaining table contact with the 28 lips.
        table_id=m.geom('table_surface').id
        m.geom_contype[table_id]=8;m.geom_conaffinity[table_id]=6
        m.geom_conaffinity[m.geom('carton_collision').id]=6
        eng=Engine(m,command)
        d=eng.d
        nextq=np.zeros(m.nq)
        vel=np.zeros(m.nv)
        force=np.empty(6)
        maxerr=0
        for j in range(len(t)):
            d.qpos[jpos]=state[j]
            nextq[jpos]=state[min(j+1,len(t)-1)]
            mj.mj_differentiatePos(m,vel,DT,d.qpos,nextq)
            d.qvel[jvel]=vel[jvel]
            i=seq[j]
            if i>=0:
                compressed[i]=d.qpos[CJ]
                shear[i]=d.qpos[SJ]
                pose[i,CJ]=compressed[i];pose[i,SJ]=shear[i]
            eng.step(gate[j])
            if i>=0:
                sealed[i]=eng.sealed
                if eng.attached:
                    maxerr=max(maxerr,abs(d.efc_pos[:3*eng.sealed.sum()]).max())
                for h,(u,v) in enumerate(d.contact.geom):
                    if u==eng.cart:u,v=v,u
                    if v==eng.cart and u in eng.cups:
                        mj.mj_contactForce(m,d,h,force)
                        normal[i].flat[eng.cups[u]]+=force[0]
                        min_dist=min(min_dist,float(d.contact.dist[h]))
                    else:
                        name=m.geom(u).name+' / '+m.geom(v).name
                        other.setdefault(name,[]).append([i,float(d.contact.dist[h])])
        print('seal residual mm',maxerr*1e3,'contact penetration',min_dist*1e3)
        assert not d.warning.number.any()
    else:maxerr=0.
    print('other',[(k,len(v),min(v),max(v),min(t[1] for t in v)) for k,v in other.items()][:10])
    for lo,hi in [(330,410),(410,564),(565,590),(590,650),(1040,1110),(1200,1310),(1340,1415),(1460,1605),(1700,1755)]:
        print(lo,hi,'seal',sealed[lo:hi].sum(axis=(1,2)).max(),'compression mm',compressed[lo:hi].max()*1e3,
              'shear mm',np.linalg.norm(shear[lo:hi],axis=-1).max()*1e3)
    assert np.all(np.isfinite(pose)) and compressed.max()<=STROKE and np.linalg.norm(shear,axis=-1).max()<=LATERAL+1e-9
    out=dict(qpos=pose,time=np.arange(N)/30,yaw_deg=np.rad2deg(yaw-yaw[0]),pitch_deg=np.rad2deg(pitch),
             ctrl=q,feedback=feedback(),valves=valves,valid=valid,sealed=sealed,cup_force=normal,
             compression=compressed,lateral=shear,physics_time=index*DT)
    np.savez_compressed(OUT/'capture.npz',**out)
    export_strokes(OUT,out)
    stats=dict(frames=N,frame_rate=30,source='marvin_20261223_180818_828340',deformation=DEFORM,
               table_xy_yaw=table().tolist(),box_final_yaw_change_deg=out['yaw_deg'][-1],
               peak_pitch_deg=out['pitch_deg'].max(),joint_adjustment_deg_p50_p95_max=np.quantile(abs(np.rad2deg(q-feedback())),[.5,.95,1]).tolist(),
               pressure_plate_contact_min_distance_mm=min_dist*1000,peak_seal_component_error_mm=maxerr*1000,
               other_contacts={k:[int(v[0][0]),int(v[-1][0]),min(t[1] for t in v)] for k,v in other.items()})
    (OUT/'capture.json').write_text(json.dumps(stats,indent=2)+'\n')
if __name__=='__main__':solve()

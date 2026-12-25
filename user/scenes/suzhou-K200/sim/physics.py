"""Position-controlled MuJoCo dynamics. The free carton only responds to contact and suction."""
import json
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation
from foundation.physics import MuJoCoEngine
from foundation.physics.limits import project_interval, project_radius
from build import D,DT,X,Z,SEAM,TABLE,HALF,AJ,CJ,STROKE,VAC_FORCE,K_CUP,D_CUP,M_CUP,DEFORM,SCENE,RESULTS,SJ,K_SIDE,D_SIDE,LATERAL
from turn_box.dynamics import parameters, surface_mu
from motion import VAC_START,VAC_STOP,VALVE_OFF,VENT,plan,smooth

class Engine(MuJoCoEngine):
    """Valve controls sealing. Each bellows always retains its passive spring."""
    def __init__(self,m,commands,vacuum=True,half=HALF):
        self.packing=parameters(m)
        self.enabled=vacuum
        self.half=half
        self.cart=m.geom('carton_collision').id
        self.deck=m.geom('table_surface').id
        self.box=m.body('carton').id
        self.names=[m.geom(i).name for i in range(m.ngeom)]
        self.cups={i:14*'LR'.index(n[4])+int(n[-2:]) for i,n in enumerate(self.names) if n.startswith('cup_')}
        self.lips=m.eq_obj1id.copy()
        if DEFORM:
            assert np.array_equal(m.body_jntadr[self.lips],SJ[:,:,0].ravel())
        else:
            assert m.nq==21 and m.neq==2
            self.groups=[[i for i,k in self.cups.items() if k//14==hand] for hand in range(2)]
        super().__init__(m, commands)
    def initialize(self):
        self.d.qpos[AJ]=self.cmd[0]
        self.update_surface()
        self.attached=False
        self.sealed=np.zeros((2,14),bool)
        self.started=np.full((2,14),np.inf)
        self.close_at=np.full(2,np.inf)
        self.valves=np.zeros(2,bool)
        if not DEFORM:self.rigid_vacuum((False,False))
    def rigid_vacuum(self,valves):
        # One weld per rigid plate. Mask only duplicate carton contacts.
        m,d=self.m,self.d
        self.valves[:]=valves
        for h,group in enumerate(self.groups):
            if not valves[h]:
                d.eq_active[h]=False
                self.sealed[h]=False
                m.geom_contype[group]=(2,4)[h]
                m.geom_conaffinity[group]=(13,11)[h]
                continue
            if d.eq_active[h]:continue
            hits=set()
            for g,j in d.contact.geom:
                if g==self.cart:g,j=j,g
                if j==self.cart and g in group:hits.add(g)
            if len(hits)<6:continue
            mj.mj_kinematics(m,d)
            plate=self.lips[h]
            hand=d.xmat[plate].reshape(3,3);cart=d.xmat[self.box].reshape(3,3)
            if abs(hand[:,0]@cart).max()<.995:continue
            rel=m.eq_data[h]
            rel[3:6]=hand.T@(d.xpos[self.box]-d.xpos[plate])
            rel[6:10]=np.roll(Rotation.from_matrix(hand.T@cart).as_quat(),1)
            d.eq_active[h]=True
            self.sealed[h,[self.cups[g]%14 for g in hits]]=True
            m.geom_contype[group]=0
            m.geom_conaffinity[group]=(12,10)[h]
        self.attached=bool(d.eq_active.any())
    def vacuum(self,valves):
        # A point seal fixes only this lip on the box. Its slide remains free.
        d=self.d;m=self.m
        # Venting takes a finite time. Preserve pressure immediately after cutoff.
        valves=np.asarray(valves,dtype=bool)
        self.close_at[self.valves & ~valves]=(self.i+round(VENT/DT))*DT
        self.close_at[valves]=np.inf
        self.valves[:]=valves
        self.sealed[self.i*DT>=self.close_at]=False
        # Once a venting lip reaches free length the seal cannot sustain tension.
        self.sealed[(~self.valves[:,None]) & (d.qpos[CJ]<.00012)]=False
        hits=set()
        for g,h in d.contact.geom:
            if g==self.cart:g,h=h,g
            if h==self.cart and g in self.cups:
                j=self.cups[g]
                if valves[j//14] and not self.sealed.flat[j]:hits.add(j)
        if hits:
            mj.mj_kinematics(m,d)
            cart=d.xmat[self.box].reshape(3,3)
            for j in sorted(hits):
                lip=self.lips[j]
                n=cart.T@d.xmat[lip].reshape(3,3)[:,0]
                p=cart.T@(d.xpos[lip]-d.xpos[self.box])
                axis=np.argmax(abs(n))
                # Full rim must lie on one flat face, even for a partial array.
                if abs(n[axis])<.995 or p[axis]*n[axis]>=0:continue
                if np.any((abs(p)+.02015>self.half) & (np.arange(3)!=axis)):continue
                if abs(abs(p[axis])-self.half[axis])>.0008:continue
                p[axis]=np.copysign(self.half[axis],p[axis])
                m.eq_data[j,3:6]=p
                self.sealed.flat[j]=True
                self.started.flat[j]=self.i*DT
        d.eq_active[:]=self.sealed.ravel()
        self.attached=bool(self.sealed.any())
        # Lumped negative-pressure contraction acts across each sealed slide.
        ramp=smooth((self.i*DT-self.started)/.16)*smooth((self.close_at[:,None]-self.i*DT)/VENT)
        d.qfrc_applied[CJ]=self.sealed*VAC_FORCE*ramp
    def update_surface(self):
        if self.packing is not None:
            self.m.geom_friction[self.deck,0] = surface_mu(self.packing, self.d.qpos, self.half)

    def step(self,valves=None):
        self.update_surface()
        if valves is None:
            valves=(False,self.enabled and round(VAC_START/DT)<=self.i<round(VALVE_OFF/DT))
        if self.attached or self.valves.any() or any(valves):
            if DEFORM:self.vacuum(valves)
            else:self.rigid_vacuum(valves)
        super().step()
    def after_step(self):
        if not DEFORM:return
        # All axial and lateral slides precede the free joint in this model.
        project_interval(self.d, CJ, CJ, 0, STROKE)
        project_radius(self.d, SJ, SJ, LATERAL)

def record(m,cmd,vacuum=True,verbose=True,*,valve_commands=None,observe=None,engine=None):
    if valve_commands is not None and np.shape(valve_commands)!=(len(cmd),2):
        raise ValueError('Expected one valve command per hand and time step')
    if engine is None:
        engine=Engine(m,cmd,vacuum)
    elif engine.m is not m or engine.cmd is not cmd or engine.i:
        raise ValueError('Expected a fresh engine for this model and command array')
    d=engine.d
    n=len(cmd);t=np.arange(n)*DT
    q=np.zeros((n,m.nq));v=np.zeros((n,m.nv))
    hit=np.zeros((n,2),int);attach=np.zeros(n,bool)
    pad=np.empty((n,2,3));load=np.zeros((n,2));wrench=np.zeros(6)
    extra={};eq_force=np.zeros((n,6));supported=np.zeros(n,bool)
    tau=np.empty((n,14))
    valves=np.zeros((n,2),bool)
    sealed=np.zeros((n,2,14),bool);cup_force=np.zeros((n,2,14))
    joint_force=np.zeros((n,2,14));seal_error=np.zeros((n,2,14))
    for i in range(n):
        q[i]=d.qpos;v[i]=d.qvel
        if i<n-1:engine.step(valve_commands[i] if valve_commands is not None else None)
        else:mj.mj_forward(m,d)
        if observe is not None:observe(i,engine)
        attach[i]=engine.attached
        pad[i,0]=d.site('pad_L').xpos;pad[i,1]=d.site('pad_R').xpos
        valves[i]=engine.valves
        sealed[i]=engine.sealed
        if attach[i] and not DEFORM:eq_force[i]=d.efc_force[:6]
        elif attach[i]:
            joint_force[i]=d.qfrc_applied[CJ]
            count=int(engine.sealed.sum())
            force=d.efc_force[:3*count].reshape(-1,3)
            offset=d.xpos[engine.lips[d.eq_active.astype(bool)]]-d.xpos[engine.box]
            eq_force[i,:3]=force.sum(0)
            eq_force[i,3:]=np.cross(offset,force).sum(0)
            seal_error[i][engine.sealed]=np.linalg.norm(d.efc_pos[:3*count].reshape(-1,3),axis=1)
        tau[i]=d.actuator_force
        for j,(g,h) in enumerate(d.contact.geom):
            if g==engine.cart:g,h=h,g
            if h==engine.cart and g==engine.deck:
                supported[i]=True;continue
            if h==engine.cart and g in engine.cups:
                a,b=divmod(engine.cups[g],14)
                mj.mj_contactForce(m,d,j,wrench)
                if not cup_force[i,a,b] and wrench[0]>0:hit[i,a]+=1
                cup_force[i,a,b]+=wrench[0]
                load[i,a]+=wrench[0]
            else:
                event=extra.setdefault((engine.names[g],engine.names[h]),[i,i,0.])
                event[1:]=[i,min(event[-1],float(d.contact.dist[j]))]
    assert not any(d.warning.number)
    R=Rotation.from_quat(np.roll(q[:,-4:],-1,axis=1)).as_matrix()
    yaw=np.rad2deg(np.unwrap(np.arctan2(R[:,1,0],R[:,0,0])))+90
    tilt=np.rad2deg(np.arccos(np.clip(R[:,2,2],-1.,1.)))
    if verbose:
        print('unexpected',list(extra.items())[:10])
        print('vac',t[attach][[0,-1]] if attach.any() else 'off','cups max',hit.max(0),'max load',load.max(0),'seal',abs(eq_force).max(0).round(2))
        print('max tilt',tilt.max(),'z range',1000*(q[:,-5]-Z).min(),1000*(q[:,-5]-Z).max(),'airborne steps',sum(~supported),'qvel',abs(v[:,AJ]).max(),abs(v[:,AJ]).argmax()//14,'max cmd rate',abs(np.diff(cmd,axis=0)).max()/DT)
        print('carton',q[-1,-7:-4],yaw[-1],'qmargin',np.minimum(q[:,AJ]-m.jnt_range[AJ,0],m.jnt_range[AJ,1]-q[:,AJ]).min())
    compression=q[:,CJ] if DEFORM else np.zeros_like(cup_force)
    lateral=q[:,SJ] if DEFORM else np.zeros((*cup_force.shape,2))
    return dict(valves=valves,compression=compression,lateral=lateral,sealed=sealed,cup_force=cup_force,vac_force=joint_force,seal_error=seal_error,time=t,qpos=q,qvel=v,ctrl=cmd,hit=hit,load=load,attached=attach,supported=supported,eq_force=eq_force,drive_force=tau,pads=pad,yaw=yaw,tilt=tilt,unexpected=extra)

def phase(t):
    events=[(2.36,'右臂翻腕'),(4.365,'靠近短端面'),(4.78,'右手吸附'),(6.08,'横拉过接缝'),(VALVE_OFF,'吸持转向'),(VAC_STOP,'关阀卸压'),(9.6,'释放与撤离'),(13.,'右臂换向'),(16.50,'右手侧推'),(19.4,'左手箱顶推转'),(21.8,'右手摆正'),(23.5,'双臂回位'),(25.,'完成')]
    return next(p for end,p in events if t<end)

def metrics(m,a):
    from onboard import pose
    from build import ARM,START_Y,SHOULDER,HOME,camera_poses,NEAR,FRONT
    from environment import check_clearance
    import xml.etree.ElementTree as ET
    q=a['qpos'];t=a['time'];z=q[:,-5];xyz=q[:,-7:-4]
    R=Rotation.from_quat(np.roll(q[:,-4:],-1,axis=1)).as_matrix()
    extents=abs(R)@HALF
    attach=np.flatnonzero(a['attached'])
    assert len(attach)>0, 'Vacuum failed to seal'
    release=attach[-1]+1
    contacts=[]
    for j,h in enumerate(a['hit'].T):
        hits=np.flatnonzero(h)
        for g in np.split(hits,np.flatnonzero(np.diff(hits)>190)+1):
            if not len(g): continue
            contacts.append(dict(side='LR'[j],first_s=t[g[0]],last_s=t[g[-1]],max_count=int(h[g].max()),peak_normal_N=a['load'][g,j].max(),
                                 peak_compression_mm=1e3*a['compression'][g[0]:g[-1]+1,j].max()))
    # Cross-check fixed body/camera transforms and the names of all robot joints.
    assert (m.nq,m.nv,m.nu,m.njnt)==((105,104,14,99) if DEFORM else (21,20,14,15))
    assert [m.joint(i).name for i in AJ]==ARM
    assert m.joint(m.njnt-1).name=='carton_free'
    assert np.array_equal(m.actuator_trnid[:,0],AJ)
    xml=ET.parse(D/'robot.urdf')
    vmax=np.array([float(xml.find(f"joint[@name='{j}']/limit").get('velocity')) for j in ARM])
    assert (np.abs(a['qvel'][:,AJ]).max(axis=0)<=vmax+1.e-6).all()
    view=mj.MjData(m)
    mj.mj_resetDataKeyframe(m,view,0)
    mj.mj_forward(m,view)
    # Check the actual mesh boundaries, including all chassis accessories.
    def limits(i):
        k=m.geom_dataid[i]
        assert k>=0
        v=m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k]+m.mesh_vertnum[k]]
        x=v@view.geom_xmat[i].reshape(3,3)[0]+view.geom_xpos[i,0]
        return x.min(),x.max()
    chassis=m.body('Chassis_Link').id
    front=max(limits(i)[1] for i in range(m.ngeom) if m.geom_group[i]==1 and m.geom_bodyid[i]==chassis)
    near=limits(m.geom('table_transfer_01').id)[0]
    line=min(limits(i)[0] for i in range(m.ngeom) if m.geom_group[i]==1 and m.geom(i).name.startswith('table_line_'))
    assert abs(front-FRONT)<1e-6 and abs(near-NEAR)<1e-6 and abs(near-front-.6)<1e-6
    cams=camera_poses()
    err=0.
    for i in range(0,len(q),40):
        view.qpos[:]=q[i];mj.mj_forward(m,view)
        for name,(p,rot) in cams.items():
            T=pose(view,name)
            err=max(err,abs(T[:3,:3]-rot).max(),abs(T[:3,3]-p).max())
    for name in ['Chassis_Link','Lift','Sliding_Block_Link','Base_L','Base_R']:
        assert m.body_weldid[m.body(name).id]==0
    assert err<1e-8
    assert np.max(np.abs(q[-1,AJ]-HOME))<1e-4
    assert np.all(np.isfinite(q))
    # Independently integrate again without vacuum and compare with the sealed case.
    control=Engine(m,a['ctrl'],False); control.advance(release)
    no_vacuum=control.d.qpos[-7:-4].copy()
    control.advance(len(q)-1)
    repeat=Engine(m,a['ctrl']);diff=0.
    for i in range(1,len(q)):
        repeat.step()
        diff=max(diff,float(np.max(abs(repeat.d.qpos-q[i]))))
    margin=min(np.minimum(u-m.jnt_range[AJ,0],m.jnt_range[AJ,1]-u).min() for u in (q[:,AJ],a['ctrl']))
    surface_gap=z-extents[:,2]-TABLE
    no_contact=np.flatnonzero(~a['supported'])
    gap=max(map(len,np.split(no_contact,np.flatnonzero(np.diff(no_contact)>1)+1)))
    mm=1000*a['compression']
    active=a['sealed']
    assert np.array_equal(active.any(axis=(1,2)),a['attached'])
    assert mm.min()>=0 and mm.max()<=1000*STROKE
    assert not np.any(a['vac_force'][~active])
    assert a['seal_error'].max()<.00025
    if DEFORM:assert active[:,1].all(axis=1).sum()>3000
    if DEFORM:assert np.all(mm[5000:7600,1]>.5*STROKE*1000)
    assert mm[-1].max()<.01
    assert np.allclose(a['cup_force'].sum(axis=2),a['load'])
    assert not active[10000:].any() and not a['valves'][10000:].any()
    if DEFORM:assert (np.ptp(mm[10000:],axis=2).max(0)>1).all()
    cups=dict(slides=84,axis_TCP=[-1,0,0],stroke_mm=1000*STROKE,
        stiffness_N_m=K_CUP,damping_Ns_m=D_CUP,moving_mass_g=1000*M_CUP,
        contraction_N=VAC_FORCE,vent_s=VENT,valve_off_s=VALVE_OFF,
        all_right_sealed_s=t[np.flatnonzero(active[:,1].all(1))[0]],
        peak_seal_error_mm=1000*a['seal_error'].max(),
        sealed_peak_mm=mm[active].max(),sealed_max_spread_mm=np.ptp(mm[active[:,1].all(1),1],axis=1).max(),
        at_valve_off_mm=mm[round(VALVE_OFF/DT),1].tolist(),
        passive_peak_mm_LR=mm[10000:].max(axis=(0,2)).tolist(),
        passive_peak_by_cup_mm_LR=mm[10000:].max(0).tolist(),
        max_residual_at_end_mm=mm[-1].max()) if DEFORM else dict(slides=0,stroke_mm=0.)
    lateral=np.linalg.norm(a['lateral'],axis=-1)*1000
    assert lateral.max()<=1000*LATERAL+1e-6 and lateral[-1].max()<.01
    cups.update(enabled=DEFORM,radial_stop_mm=1000*LATERAL if DEFORM else 0,
        shear_N_m=K_SIDE if DEFORM else 0, shear_Ns_m=D_SIDE if DEFORM else 0,
        peak_shear_mm=lateral.max(),sealed_shear_mm=lateral[active].max(),
        passive_shear_mm_LR=lateral[10000:].max(axis=(0,2)).tolist(),
        release_forward_excursion_mm=1000*np.ptp(xyz[round(VALVE_OFF/DT):9001,0]))
    stats=dict(engine=mj.__version__,duration_s=t[-1],step_s=DT,arm_dof=14,box_dof=6,cups=cups,
        reference_episode=0,shoulder_height_m=SHOULDER,
        chassis_front_x_m=front,deck_near_edge_x_m=near,deck_gap_m=near-front,
        roller_frame_min_x_m=line,roller_min_projected_gap_m=line-front,
        workshop_clearance=check_clearance(m),return_error_rad=float(abs(q[-1,AJ]-HOME).max()),
        surface_z_m=TABLE,seam_y_m=SEAM,
        start_xyz_m=xyz[0].tolist(),seal_s=t[attach[0]],release_s=t[release],
        box_center_crosses_seam_s=t[np.argmax(xyz[:,1]>SEAM)],
        fully_on_smooth_table_s=t[np.argmax(xyz[:,1]-extents[:,1]>SEAM)],
        release_xyz_m=xyz[release].tolist(),final_xyz_m=xyz[-1].tolist(),
        transfer_y_mm=1000*(xyz[release,1]-START_Y),final_y_shift_mm=1000*(xyz[-1,1]-START_Y),
        rotation_deg={str(s):a['yaw'][round(s/DT)] for s in (8,16,19,22,24)},
        max_tilt_deg=a['tilt'].max(),max_abs_center_height_error_mm=1000*abs(z-Z).max(),
        peak_bottom_clearance_mm=1000*surface_gap.max(),max_support_gap_ms=gap*DT*1e3,
        min_edge_clearance_mm=1000*min((xyz[:,0]-extents[:,0]).min()-(X-.36059),X+.33018-(xyz[:,0]+extents[:,0]).max()),
        vacuum_disabled_transfer_y_mm=(no_vacuum[1]-START_Y)*1e3,
        vacuum_disabled_final_y_mm=(control.d.qpos[-6]-START_Y)*1e3,
        trajectory_error=diff,max_camera_transform_error=float(err),
        max_abs_joint_speed_rad_s=abs(a['qvel'][:,AJ]).max(),min_joint_margin_rad=margin,
        contacts=contacts,other_contacts=[str(v) for v in a['unexpected']])
    assert abs(stats['rotation_deg']['8']-90)<1.
    assert 0<stats['box_center_crosses_seam_s']<stats['fully_on_smooth_table_s']<8.
    assert [c['side'] for c in sorted(contacts,key=lambda c:c['first_s']) if c['first_s']>10]==['R','L','R']
    assert not np.any(np.all(a['hit']>0,axis=1))
    assert len(attach)>3000 and stats['transfer_y_mm']>650 and abs(stats['vacuum_disabled_transfer_y_mm'])<15
    assert not stats['other_contacts'] and stats['min_edge_clearance_mm']>0
    assert abs(a['yaw'][-1]-180)<2 and stats['max_tilt_deg']<.15
    assert margin>0 and diff<1e-7 and stats['max_abs_center_height_error_mm']<.5
    return stats

def export_strokes(out,a):
    names=[f'{s}{j:02d}_{axis}_mm' for s in 'LR' for j in range(14) for axis in 'YZ']
    data=np.column_stack((a['time'],1000*a['lateral'].reshape(len(a['time']),56)))
    np.savetxt(out/'lateral.csv',data,delimiter=',',header=','.join(['time_s',*names]),
               comments='',fmt='%.4f')
    names=[f'{s}{j:02d}_mm' for s in 'LR' for j in range(14)]
    header=','.join(['time_s','valve_L','valve_R','sealed_L','sealed_R',*names])
    data=np.column_stack((a['time'],a['valves'],a['sealed'].sum(axis=2),
                          1000*a['compression'].reshape(len(a['time']),28)))
    np.savetxt(out/'strokes.csv',data,delimiter=',',header=header,comments='',
               fmt=['%.3f']+['%d']*4+['%.3f']*28)


def run():
    m=mj.MjModel.from_xml_path(str(SCENE))
    cmd=plan(m)
    a=record(m,cmd)
    stats=metrics(m,a)
    print(json.dumps(stats,indent=2))
    out=RESULTS;out.mkdir(exist_ok=True,parents=True)
    (out/'metrics.json').write_text(json.dumps(stats,indent=2)+'\n')
    export_strokes(out,a)
    del a['unexpected']
    np.savez_compressed(out/'motion.npz',**a)

if __name__=='__main__':run()

"""Attach the calibrated K200 to the two seven-axis URDF chains, in product XYZ."""
from pathlib import Path
import json, hashlib, os
import numpy as np
from scipy.spatial.transform import Rotation
import xml.etree.ElementTree as ET
import carton, tables

D=Path(__file__).resolve().parent
CONFIG=json.loads((D.parent/'config/v1.json').read_text())
PARAM=CONFIG['physics']
# Master switch. Keep builds and recordings separate, including live playback.
def _deformation():
    value=os.getenv('K200_CUP_DEFORMATION','1' if CONFIG['cup_deformation'] else '0').strip().lower()
    if value in {'1','true','on'}:return True
    if value in {'0','false','off'}:return False
    raise ValueError("K200_CUP_DEFORMATION must be 1 or 0")

DEFORM=_deformation()
SCENE=D/('scene.xml' if DEFORM else 'scene_rigid.xml')
RESULTS=D/'results' if DEFORM else D/'results'/'rigid'
SOURCE=D/'robot.urdf'
CAL=json.loads((D/'calibration.json').read_text())
FIT=CAL['fit']
FRONT=.4412814676761627
CLEARANCE=float(PARAM['gap_m'])
NEAR=FRONT+CLEARANCE
X=NEAR+tables.DEPTH/2
TABLE=tables.H
HALF=carton.HALF
SEAM=-.140
START_Y=SEAM-HALF[0]-.043
START_X=1.306
SHOULDER=float(PARAM['shoulder_m'])
HOME=np.deg2rad(np.concatenate([FIT['arm'][s]['angles_deg'] for s in 'LR']))
Z=TABLE+HALF[2]
DT=float(PARAM['step_s'])
# Linear stroke measured at the lip along the inward plate normal (metres).
STROKE=float(PARAM['stroke_m'])
K_CUP=float(PARAM['axial_stiffness_N_per_m'])       # N/m, effective linear rate
D_CUP=float(PARAM['axial_damping_Ns_per_m'])         # N s/m
M_CUP=.012        # kg movable part per cup
VAC_FORCE=K_CUP*.016 # N, effective contraction force at full vacuum
LATERAL=float(PARAM['lateral_radius_m'])      # isotropic radial stop in the plane of the plate
K_SIDE=float(PARAM['lateral_stiffness_N_per_m'])        # N/m
D_SIDE=float(PARAM['lateral_damping_Ns_per_m'])         # N s/m
AJ=np.r_[0:7,49:56] if DEFORM else np.arange(14)
CJ=np.r_[7:49:3,56:98:3].reshape(2,14) if DEFORM else np.empty((2,0),int)
SJ=CJ[:,:,None]+[1,2]
ZERO=np.zeros(42 if DEFORM else 0)
ARM=[f'Joint{j}_{s}' for s in 'LR' for j in range(1,8)]
COL=dict(group=3,rgba='0 0 0 0',mass=0)
def vec(a):
    if isinstance(a,str):return a
    if isinstance(a,(list,tuple,np.ndarray)):return ' '.join(f'{x:.12g}' for x in a)
    return str(a)
def sub(p,tag,**attrs):
    return ET.SubElement(p,tag,{k:vec(v) for k,v in attrs.items()})
def camera(w,name,eye,look,fovy):
    v=np.subtract(look,eye);u=np.cross(v,[0,0,1]);u/=np.linalg.norm(u); b=np.cross(u,v);b/=np.linalg.norm(b)
    sub(w,'camera',name=name,pos=eye,xyaxes=np.r_[u,b],fovy=fovy)
def motor(b,act,name,typ,axis,limits,kp,kv,force,armature):
    sub(b,'joint',type=typ,axis=axis,range=limits,name=name,armature=armature,damping=.55)
    sub(act,'position',joint=name,name=name,kp=kp,kv=kv,ctrlrange=limits,forcerange=[-force,force])
def inertial(b,link):
    I=link.find('inertial')
    sub(b,'inertial',mass=I.find('mass').get('value'),pos=I.find('origin').get('xyz'),fullinertia=[float(I.find('inertia').get('i'+c)) for c in ['xx','yy','zz','xy','xz','yz']])
def camera_poses():
    # Measured housings in k200/src/body.py, assumed optical centre on lens face.
    r=Rotation.from_euler('z',.01).as_matrix()
    pitch=Rotation.from_euler('y',np.pi/6).as_matrix()
    origin=np.array([.216,.471,SHOULDER])
    axes=np.array([[0,0,1],[-1,0,0],[0,-1,0]])  # OpenCV right, down, forward
    return dict(head=(origin+r@([.03,0,.221]+pitch@[.091,.010,0]),r@pitch@axes),
                front_fisheye=(origin+r@[.141,0,-.014],r@axes))

def onboard(world):
    models=json.loads((D/'camera_models.json').read_text())
    for name,(p,R) in camera_poses().items():
        k=models[name]
        w,h=k['resolution']
        gl=Rotation.from_matrix(R@np.diag([1,-1,-1]))
        sub(world,'camera',name=name,mode='fixed',pos=p,quat=np.roll(gl.as_quat(),1),
            projection=k['projection'],resolution=[w,h],ipd=0,
            sensorsize=[w/1000,h/1000],focalpixel=[k['fx'],k['fy']],
            principalpixel=[(w-1)/2-k['cx'],(h-1)/2-k['cy']],distortion=k['distortion'])

def tool(tcp,s,bodies):
    b=sub(tcp,'body',name='suction_'+s,gravcomp=1)
    bodies['suction_'+s]=b
    # Split the original 900 g tool estimate between plate and moving lips.
    sub(b,'inertial',mass=.90-14*M_CUP*DEFORM,pos=[.061,0,.130],fullinertia=[.00434859,.00420741,.00113045,-.000001535,-.00050761,-.000001786])
    kw=COL|dict(contype=2 if s=='L' else 4,conaffinity=13 if s=='L' else 11)
    lip,_,zc=FIT['pad_center_in_TCP_m']
    pitch,row=np.array(FIT['shared_pitch_mm'])*.001
    # The right wrist turns over. Its two inspection views look from opposite sides.
    if s=='R':
        sub(b,'camera',name='cup_R',pos=[lip-.029,.240,zc],xyaxes='0 0 -1 -1 0 0',fovy=56)
    sub(b,'camera',name='cup_L' if s=='L' else 'cup_R_alt',pos=[lip-.029,-.240,zc],
        xyaxes='0 0 1 -1 0 0',fovy=56)
    n=0
    for y,count in ((row,5),(0,4),(-row,5)):
        for j in range(count):
            z=zc+pitch*(j-(count-1)/2)
            rad=.02015
            key=f'{s}_{n:02d}'
            if DEFORM:
                stem=sub(b,'body',name='stem_'+key,pos=[lip,y,z],gravcomp=1)
                bodies['stem_'+key]=stem
                sub(stem,'inertial',pos=[-.024,0,0],mass=M_CUP/3,diaginertia=[8e-7,7e-7,7e-7])
                sub(stem,'joint',name='spring_'+key,type='slide',axis=[-1,0,0],range=[0,STROKE],
                    springref=0,stiffness=K_CUP,damping=D_CUP,solreflimit='.002 1',solimplimit='.97 .999 .0001')
                child=sub(stem,'body',name='lip_'+key,pos=[0,0,0],gravcomp=1)
                bodies['lip_'+key]=child
                sub(child,'inertial',pos=[-.006,0,0],mass=2*M_CUP/3,diaginertia=[1.6e-6,1.3e-6,1.3e-6])
                for label,axis in [('Y',[0,1,0]),('Z',[0,0,1])]:
                    sub(child,'joint',name='shear'+label+'_'+key,type='slide',axis=axis,range=[-LATERAL,LATERAL],
                        springref=0,stiffness=K_SIDE,damping=D_SIDE,solreflimit='.002 1',solimplimit='.97 .999 .0001')
                sub(child,'geom',name='cup_'+key,type='capsule',size=rad,
                    fromto=[-.043+rad,0,0,-rad,0,0],priority=2,
                    solref='.002 1',solimp='.94 .995 .0004',friction='.69 .002 .0001',**kw)
            else:
                sub(b,'geom',name='cup_'+key,type='capsule',size=rad,
                    fromto=[lip-.043+rad,y,z,lip-rad,y,z],priority=2,
                    solref='.006 1',solimp='.75 .94 .002',friction='.69 .002 .0001',**kw)
            n+=1
    for name,pos,size in [
        ('mount',[0,0,.032],[.037,.048,.008]),
        ('rail',[lip-.064,0,zc+.0025],[.022,.0615,.1425]),
        ('elbow',[lip-.067,0,zc+.081],[.013,.016,.025])]:
        sub(b,'geom',name=f'shell_{s}_{name}',type='box',pos=pos,size=size,**kw)
    sub(b,'site',name='pad_'+s,type='sphere',size=.003,group=3,rgba='0 0 0 0',pos=[lip,0,zc])

def robot(a,w,act,*,shoulder=None):
    if shoulder is None:shoulder=SHOULDER
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest()==CAL['urdf_sha256']
    r=ET.parse(SOURCE)
    links={v.get('name'):v for v in r.findall('link')}
    base=sub(w,'body',name='Chassis_Link')
    sub(base,'geom',name='base_collision',type='box',pos=[.00064,0,.159],
        size=[.44064,.755,.159],contype=16,conaffinity=7,**COL)
    sub(base,'geom',name='mast_collision',type='box',pos=[-.025,.468,1.25],
        size=[.124,.136,.91],contype=16,conaffinity=7,**COL)
    lift=sub(base,'body',name='Lift',pos=[0,0,shoulder-1.324])
    T=np.array(CAL['T_product_from_reference_arms_only'])
    ref=sub(lift,'body',name='Arm_reference',pos=T[:3,3]+[0,0,.075],
            quat=np.roll(Rotation.from_matrix(T[:3,:3]).as_quat(),1))
    bodies={'Chassis_Link':base,'Lift':lift}
    for j in r.findall('joint'):
        name=j.get('name');child=j.find('child').get('link')
        if child not in ('Sliding_Block_Link','Left_Base_Link','Right_Base_Link','Base_L','Base_R','TCP_Link_L','TCP_Link_R') and name not in ARM:continue
        par=ref if child=='Sliding_Block_Link' else bodies[j.find('parent').get('link')]
        o=j.find('origin')
        rot=Rotation.from_euler('xyz',np.fromstring(o.get('rpy'),sep=' '))
        b=sub(par,'body',name=child,pos=o.get('xyz'),quat=np.roll(rot.as_quat(),1),gravcomp=1)
        bodies[child]=b
        link=links[child]
        if name in ARM or child.startswith('Base_'):
            inertial(b,link)
            file=link.find('collision/geometry/mesh').get('filename').split('/meshes/')[1]
            sub(a,'mesh',name='hull_'+child,file='assets/robot/'+file,inertia='convex')
            is_left=child.endswith('_L')
            sub(b,'geom',type='mesh',mesh='hull_'+child,name='hull_'+child,
                contype=2 if is_left else 4,conaffinity=13 if is_left else 11,**COL)
        if name in ARM:
            lim=j.find('limit')
            span=[float(lim.get(k)) for k in ('lower','upper')]
            i=ARM.index(name)%7
            props=([14500,14500,8400,8400,2400,2400,2000][i],[480,480,180,220,32,32,26][i],float(lim.get('effort')),.055)
            motor(b,act,name,'hinge',j.find('axis').get('xyz'),span,*props)
        if child.startswith('TCP_Link_'):tool(b,child[-1],bodies)
    onboard(w)
    return bodies

def scene(visual=True,*,shoulder=None,rig=None):
    root=ET.Element('mujoco',model='K200 | suction transfer')
    sub(root,'compiler',angle='radian',autolimits='true',inertiafromgeom='auto',balanceinertia='false')
    sub(root,'option',timestep=DT,integrator='implicitfast',cone='elliptic',impratio=4,solver='Newton',iterations=50,tolerance='1e-10')
    sub(root,'statistic',center='.78 .24 1',extent=3.1)
    vis=sub(root,'visual')
    sub(vis,'global',azimuth=212,elevation=-24,offwidth=1920,offheight=1080)
    sub(vis,'quality',shadowsize=2048,offsamples=4)
    sub(vis,'headlight',ambient='.35 .36 .37',diffuse='.51 .50 .49',specular='.17 .17 .17')
    a=sub(root,'asset');w=sub(root,'worldbody');act=sub(root,'actuator')
    sub(w,'light',pos='1.8 -1.5 3.8',dir='-.45 .36 -1',diffuse='.52 .51 .50',specular='.12 .12 .12',castshadow='true')
    sub(w,'geom',type='plane',size='0 0 .1',name='floor',contype=8,conaffinity=7,**COL)
    camera(w,'overview',[2.45,2.49,2.35],[.85,.23,.95],46)
    sub(w,'camera',name='top',pos=[1.18,.17,3.33],xyaxes='0 -1 0 1 0 0',fovy=32)
    bodies=robot(a,w,act,shoulder=shoulder)
    center=[START_X,START_Y,Z+.00005]
    # Keep the deck under the compressed array within the 0.5 mm contact budget.
    surface = dict(solref=(.008,1), solimp=(.99,.99,.0005)) if DEFORM else None
    tables.add_tables(a,w,x=X,y=SEAM+tables.DECK_LENGTH/2,side=-1,surface_kw=surface)
    carton.add(a,w,center,-np.pi/2,mass=.65)
    if visual:
        from mechanical import add_visuals
        from environment import add_cell
        from bellows import add_bellows
        add_visuals(a,bodies,rig=rig)
        add_bellows(a,bodies)
        add_cell(a,w)
    else:
        for parent in root.iter():
            for g in parent.findall("geom[@group='1']"):parent.remove(g)
        for tag in ('material','texture','mesh'):
            for e in a.findall(tag):
                if tag!='mesh' or e.get('file','').startswith(('assets/carton','assets/tables')):a.remove(e)
    eq=sub(root,'equality')
    for s in 'LR':
        if not DEFORM:
            sub(eq,'weld',name='vacuum_'+s,body1='suction_'+s,body2='carton',active='false',
                solref=[.005,1],solimp=[.94,.99,.0005],torquescale=.22)
            continue
        for n in range(14):
            key=f'{s}_{n:02d}'
            # At seal time the second anchor becomes the point on the carton.
            sub(eq,'connect',name='vacuum_'+key,body1='lip_'+key,body2='carton',active='false',
                anchor=[0,0,0],solref=[.003,1],solimp=[.97,.999,.0001])
    act[:]=sorted(act,key=lambda u:ARM.index(u.get("joint")))
    sub(sub(root,'keyframe'),'key',name='home',qpos=np.r_[HOME[:7],ZERO,HOME[7:],ZERO,center,2**-.5,0,0,-2**-.5],ctrl=HOME)
    return root

def build(visual=True):
    root=scene(visual)
    ET.indent(root)
    ET.ElementTree(root).write(SCENE if visual else D/'debug.xml',encoding='unicode')

if __name__=='__main__':build()

"""A second, measurement-registered scene. Leave the 600 mm test cell untouched."""
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
import build,mechanical,tables
from build import D,DEFORM,sub,vec
from .registration import HEIGHT,table,sensor,box,feedback,MODELS
from .source import BASE

XML=D/('dec23.xml' if DEFORM else 'dec23_rigid.xml')

def make():
    # Reuse fixed assets with the tape, labels and deck in registration.
    build.SHOULDER=HEIGHT
    mechanical.OUTPUT=D/'assets'/'k200_capture'
    mechanical.MANIFEST=mechanical.OUTPUT/'rig.json'
    root=build.scene(True)
    w=root.find('worldbody')
    for e in list(w):
        if e.get('name') in ('table_transfer','table_line','table_surface','overview'):w.remove(e)
    tmp=ET.Element('asset')
    x,y,yaw=table()
    tables.add_tables(tmp,w,x=x,y=y,yaw=yaw,side=-1)
    build.camera(w,'overview',[2.46,2.99,2.60],[.77,.26,.97],43)
    for name in MODELS:
        c=w.find(f"camera[@name='{name}']")
        p,r=sensor(name)
        c.set('pos',vec(p))
        c.set('quat',vec(np.roll(Rotation.from_matrix(r@np.diag([1,-1,-1])).as_quat(),1)))
        c.set('focalpixel',vec([MODELS[name]['fx'],MODELS[name]['fy']]))
    for h,s in enumerate('LR'):
        # The recorded flange is clocked +/-90 degrees about tool Z relative
        # to the product rest pose. Preserve the exact CAD geometry downstream.
        tcp=w.find(f".//body[@name='TCP_Link_{s}']")
        a=Rotation.from_quat(np.roll(np.fromstring(tcp.get('quat'),sep=' '),-1))
        b=Rotation.from_euler('z',(1-2*h)*np.pi/2)
        tcp.set('quat',vec(np.roll((a*b).as_quat(),1)))
        # Match the longitudinal extension of the measured tool to the CAD tool.
        extra=.179244-build.FIT['pad_center_in_TCP_m'][2]
        tcp.set('pos',vec(np.fromstring(tcp.get('pos'),sep=' ')+a.apply([0,0,extra])))
        sub(tcp,'geom',name='spacer_'+s,type='cylinder',size=[.036,(extra+.004)/2],
            pos=[0,0,-extra/2],material='k200_silver',group=1,contype=0,conaffinity=0,mass=0)
    p,r,*_=box()
    home=feedback()[0]
    quat=np.roll(Rotation.from_matrix(r[0]).as_quat(),1)
    carton=w.find("body[@name='carton']")
    # Face the labelled panel in the same direction as the recording.
    for part in carton.findall("geom[@group='1']"):
        part.set("quat","0 0 0 1")
    carton.set('pos',vec(p[0]));carton.set('quat',vec(quat))
    k=root.find('keyframe/key')
    k.set('qpos',vec(np.r_[home[:7],build.ZERO,home[7:],build.ZERO,p[0],quat]))
    k.set('ctrl',vec(home))
    ET.indent(root)
    ET.ElementTree(root).write(XML,encoding='unicode')

if __name__=='__main__':make()

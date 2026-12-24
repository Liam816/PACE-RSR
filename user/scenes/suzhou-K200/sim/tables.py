"""Joined worktables for the fixed-base Marvin scene.

build_assets() consumes the user's blender.glb and companion collision.glb
files.  Once exported, add_tables() needs only the Python standard library.
All distances in metres. +X is robot forward, +Y is robot left and +Z is up.
"""
from __future__ import annotations
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

DIR = Path(__file__).resolve().parent
ASSETS = DIR/'assets/tables'
H = .69454
DECK_LENGTH = 1.52118
DEPTH = .72118
LINE_LENGTH = 1.01925
ROLLER_TOP = .70093
SEAM = DECK_LENGTH/2
GAP_TO_CENTER = SEAM + LINE_LENGTH/2

def vec(v):
    return ' '.join(f'{x:.10g}' for x in v)

def attach(parent, tag, **options):
    fields={k:vec(v) if isinstance(v,(list,tuple)) else str(v) for k,v in options.items()}
    return ET.SubElement(parent,tag,fields)

def layout(x,y,side=-1,yaw=0.):
    """Table centres and seam in world XY. x,y specify the smooth deck centre."""
    if side not in (-1,1):
        raise ValueError('side must be -1 (right conveyor) or +1 (left conveyor)')
    def along(d):
        return (x-side*d*math.sin(yaw),y+side*d*math.cos(yaw))
    return dict(transfer=along(0),line=along(GAP_TO_CENTER),seam=along(SEAM),
                support=along(LINE_LENGTH/2))

def add_tables(asset, world, x, y=0., side=-1, yaw=0., prefix='assets/tables/', surface_kw=None):
    """Add the GLB visuals and per-component collision hulls to an MJCF.

    Marked edge of the deck faces the robot (-X). Positive yaw rotates both
    models counter-clockwise. One rectangular contact slab replaces only the
    top contact with the 11 individual rolls and the sheet. No welded seam.
    """
    manifest=json.loads((ASSETS/'components.json').read_text())
    xy=layout(x,y,side,yaw)
    # Authoring axes in the exports are length, depth, up.
    angle=yaw-math.pi/2
    rot=(math.cos(.5*angle),0,0,math.sin(.5*angle))
    col=dict(group=3,rgba=(0,0,0,0),contype=8,conaffinity=7,mass=0)
    for name in ['transfer','line']:
        body=attach(world,'body',name='table_'+name,pos=(*xy[name],0.),quat=rot)
        model=manifest[name]
        for part in model['materials']:
            key=part['id']
            mesh=key+'_mesh'
            attach(asset,'mesh',name=mesh,file=prefix+key+'.obj',inertia='shell')
            mat=dict(name=key+'_mat',rgba=part['rgba'],metallic=part['metallic'],
                     roughness=part['roughness'],shininess=.12+.65*(1.-part['roughness']),
                     specular=.08+.40*part['metallic'])
            if part['texture']:
                mat['texture']=key+'_tex'
                attach(asset,'texture',name=mat['texture'],type='2d',file=prefix+part['texture'])
            attach(asset,'material',**mat)
            attach(body,'geom',name=key,type='mesh',mesh=mesh,material=mat['name'],
                   mass=0,contype=0,conaffinity=0,group=1)
        for hull in model['colliders']:
            key='table_'+name+'_'+hull['name']
            attach(asset,'mesh',name=key,vertex=hull['vertex'],face=hull['face'],
                   inertia='convex')
            # Preserve the exact triangulated surfaces for inspection in group 4.
            # Only the 12 coplanar supports relinquish contact to table_surface.
            attrs=(col|dict(group=4,contype=0,conaffinity=0)) if hull['covered'] else col
            attach(body,'geom',name=key,mesh=key,type='mesh',pos=hull['pos'],**attrs)
    half_z=.012
    options=col|dict(friction=(.20,.001,.0001),priority=1,solref=(.012,1),
                     solimp=(.95,.99,.0005))
    options.update(surface_kw or {})
    attach(world,'geom',type='box',name='table_surface',pos=(*xy['support'],H-half_z),
           quat=rot,size=((DECK_LENGTH+LINE_LENGTH)/2,DEPTH/2,half_z),**options)
    return xy

def _write_obj(path, pieces):
    """One draw per material. Preserve GLB split normals and UV seams."""
    import numpy as np
    vertex=np.concatenate([v[0] for v in pieces])
    normal=np.concatenate([v[1] for v in pieces])
    offsets=np.cumsum([0]+[len(v[0]) for v in pieces])[:-1]
    idx=np.concatenate([p[2]+origin+1 for origin,p in zip(offsets,pieces)])
    has_uv=pieces[0][3] is not None
    with path.open('w',encoding='ascii') as f:
        f.write('# GLB vertex order and normals. Local axes: length, depth, up (metres).\n')
        np.savetxt(f,vertex,fmt='v %.9g %.9g %.9g')
        np.savetxt(f,normal,fmt='vn %.8g %.8g %.8g')
        if has_uv:
            np.savetxt(f,np.concatenate([v[3] for v in pieces]),fmt='vt %.8g %.8g')
            np.savetxt(f,np.repeat(idx,3,axis=1),fmt='f %i/%i/%i %i/%i/%i %i/%i/%i')
        else:
            np.savetxt(f,np.repeat(idx,2,axis=1),fmt='f %i//%i %i//%i %i//%i')
    return len(idx)

def build_assets(root=DIR/'assets'/'sources'):
    """Offline import from the bundled table GLBs."""
    import numpy as np
    import trimesh as tr
    import struct
    import hashlib
    from collections import defaultdict

    ASSETS.mkdir(exist_ok=True,parents=True)
    pack={}
    for kind in ['transfer','line']:
        models=Path(root)/('metal_'+kind)
        files=[models/'blender.glb',models/'多帧贴图_三角面碰撞.glb']
        pack[kind]=rec=dict(sources={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
                            materials=[],colliders=[])
        grouped=defaultdict(list)
        parts={}
        # Keep the foot pads grounded and the roll diameter round. Shorten the
        # threaded levelling zone only, by 6.39 mm. No roll pitch change.
        def orient(points):
            v=np.array(points)[:,[0,2,1]].copy()
            v[:,1]*=-1
            if kind=='line':
                v[:,2]-=(ROLLER_TOP-H)*np.clip((v[:,2]-.025)/(.077-.025),0,1)
            return v
        data=files[0].read_bytes()
        h=json.loads(data[20:20+struct.unpack_from('<I',data,12)[0]])
        mats={m['name']:m['pbrMetallicRoughness'] for m in h['materials']}
        visual=tr.load(files[0],process=False)
        for node in visual.graph.nodes_geometry:
            T,k=visual.graph[node]
            item=visual.geometry[k]
            xyz=orient(tr.transform_points(item.vertices,T))
            normal=item.vertex_normals@np.linalg.inv(T[:3,:3])
            normal=normal[:,[0,2,1]]
            normal[:,1]*=-1.
            normal/=np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1e-12)
            m=item.visual.material
            parts[m.name]=m
            with_texture=m.baseColorTexture is not None or m.metallicRoughnessTexture is not None
            grouped[m.name].append((xyz,normal,item.faces,item.visual.uv if with_texture else None))
        for i,name in enumerate(sorted(grouped)):
            m=parts[name];pbr=mats[name]
            key=f'table_{kind}_{i+1:02d}'
            factor=np.array(pbr.get('baseColorFactor',[1,1,1,1]))
            rgb=np.where(factor[:3]<=.0031308,12.92*factor[:3],1.055*factor[:3]**(1./2.4)-.055)
            rough=float(pbr.get('roughnessFactor',1))
            metal=float(pbr.get('metallicFactor',1))
            tex=None
            if m.baseColorTexture is not None:
                tex=key+'.png'
                m.baseColorTexture.convert('RGB').save(ASSETS/tex)
            if m.metallicRoughnessTexture is not None:
                # The compatibility viewer uses scalar specular/shininess. Retain
                # the measured roughness variation as a subtle brushed finish.
                from PIL import Image
                mr=np.asarray(m.metallicRoughnessTexture)/255.
                rough*=mr[:,:,1].mean()
                metal*=mr[:,:,2].mean()
                tex=key+'.png'
                tone=np.clip(1.-.5*(mr[:,:,1]-rough),.88,1.)
                Image.fromarray(np.repeat(np.rint(tone*255).astype('uint8')[:,:,None],3,2)).save(ASSETS/tex)
            count=_write_obj(ASSETS/(key+'.obj'),grouped[name])
            rec['materials'].append(dict(id=key,source=name,rgba=[*rgb,1.],
                                         triangles=count,metallic=metal,roughness=rough,texture=tex))
        collision=tr.load(files[1],process=False)
        for node in sorted(collision.graph.nodes_geometry):
            T,k=collision.graph[node]
            obj=collision.geometry[k]
            v=orient(tr.transform_points(obj.vertices,T))
            center=(v.min(axis=0)+v.max(axis=0))*.5
            covered=node=='Deck' or node.startswith('Roller_')
            if covered:
                assert abs(v[:,2].max()-H)<1.e-6
            rec['colliders'].append(dict(name=node,pos=center.tolist(),vertex=vec((v-center).ravel()),
                                           face=' '.join(map(str,obj.faces.ravel())),covered=covered))
        rec.update(visual_parts=len(visual.graph.nodes_geometry),
                   triangles=sum(m['triangles'] for m in rec['materials']),
                   collision_triangles=sum(len(g['face'].split())//3 for g in rec['colliders']))
        assert (rec['triangles'],rec['collision_triangles'])==(
            (154212,712) if kind=='transfer' else (179732,1678))
        print(kind,rec['triangles'],'visual triangles and',len(rec['colliders']),'collision pieces')
    (ASSETS/'components.json').write_text(json.dumps(pack,ensure_ascii=False,indent=2)+'\n')

if __name__=='__main__':
    build_assets()

"""Import the standalone workshop at the surveyed K200 pose.

Run this module once to regenerate assets/cell. The MJCF builder calls add_cell
and needs only the converted assets, not the external GLBs or trimesh.
"""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import struct
import xml.etree.ElementTree as ET


HERE = Path(__file__).resolve().parent
SOURCE = HERE / 'assets' / 'sources' / 'cell'
ASSETS = HERE / 'assets' / 'cell'
MANIFEST = ASSETS / 'manifest.json'
POWER_DY = -.160
COLLISION_RADIUS = 2.8
REPLACED = ('LINE_B01_Roller', 'LINE_B02_Table', 'COL_B01_Roller', 'COL_B02_Table')


def vec(v):
    return ' '.join(f'{x:.12g}' for x in v)


def add_cell(asset, world):
    """Add static workshop visuals and independent close-range collision pieces."""
    data = json.loads(MANIFEST.read_text())
    for rec in data['materials']:
        key = rec['id']
        ET.SubElement(asset, 'mesh', name=key, file=f'assets/cell/{key}.obj', inertia='shell')
        for tex in rec['textures'].values():
            ET.SubElement(asset, 'texture', name=tex, type='2d', file=f'assets/cell/{tex}.png')
        mat = ET.SubElement(asset, 'material', name=key, rgba=vec(rec['rgba']),
                            metallic=str(rec['metallic']), roughness=str(rec['roughness']),
                            specular=str(.05+.4*rec['metallic']),
                            shininess=str(.08+.65*(1-rec['roughness'])),
                            emission=str(rec['emission']))
        for role, tex in rec['textures'].items():
            ET.SubElement(mat, 'layer', role=role, texture=tex)
        ET.SubElement(world, 'geom', name=key, type='mesh', mesh=key, material=key,
                      pos=vec(rec['origin']), group='1', contype='0', conaffinity='0', mass='0')
    for hull in data['colliders']:
        key = hull['id']
        ET.SubElement(asset, 'mesh', name=key, vertex=hull['vertex'], face=hull['face'],
                      inertia='convex')
        ET.SubElement(world, 'geom', name=key, type='mesh', mesh=key, pos=vec(hull['origin']),
                      group='3', contype='8', conaffinity='7', mass='0', rgba='0 0 0 0')
    return data


def check_clearance(model):
    """Check fixed pairs which contact generation skips by design.

    Call this on the full K200 MJCF. This does not check the driven arms,
    and only considers the collision proxies provided by the workshop.
    """
    import mujoco as mj
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    nearby = json.loads(MANIFEST.read_text())['colliders']
    tables = [i for i in range(model.ngeom)
              if model.geom_group[i] == 3 and model.geom(i).name.startswith('table_')]
    checks = {}
    for name, ids in [('tables', tables), ('base', [model.geom('base_collision').id])]:
        distance, part, obstacle = min(
            (mj.mj_geomDistance(model, data, i, model.geom(h['id']).id, 5., None),
             model.geom(i).name, h['source'])
            for h in nearby for i in ids
        )
        if distance <= 0:
            raise ValueError(f'Workshop collision: {part} vs {obstacle} ({distance:.6f} m)')
        checks[name] = dict(distance_m=distance, part=part, obstacle=obstacle)
    return checks


def _place(node, v):
    # The external power supply overlaps the side of the chassis in the
    # delivered static scene. Move its parts and just the plug end of Feed.
    if node in ('Power supply', 'COL_Power supply', 'Status', 'Vent') or node.startswith('Vent.'):
        v[:, 1] += POWER_DY
    elif node == 'Feed':
        import numpy as np
        u = np.clip((.90-v[:, 0])/.50, 0., 1.)
        v[:, 1] += POWER_DY*u*u*(3-2*u)


def _collisions(scene, transform):
    """One convex shell per nearby source part. Keep open space between parts."""
    import numpy as np
    import trimesh as tr
    parts = []
    for node in sorted(scene.graph.nodes_geometry):
        if node.startswith(REPLACED + ('COL_Epoxy floor',)):
            continue
        matrix, geom = scene.graph[node]
        g = scene.geometry[geom]
        v = tr.transform_points(g.vertices, transform @ matrix)
        _place(node, v)
        lo, hi = v.min(0), v.max(0)
        nearest = np.maximum(np.maximum(lo[:2], -hi[:2]), 0)
        if np.linalg.norm(nearest) > COLLISION_RADIUS or lo[2] > COLLISION_RADIUS:
            continue
        origin = (lo+hi)/2
        parts.append(dict(id=f'cell_hull_{len(parts):03}', source=node,
                          bounds=[lo.tolist(), hi.tolist()], origin=origin.tolist(),
                          vertex=vec((v-origin).ravel()), face=' '.join(map(str, g.faces.ravel()))))
    return parts


def _textures(key, m):
    from PIL import Image
    maps = {}
    if m.baseColorTexture is not None:
        # Embree's shader expects the three images at one common resolution.
        # Keep the original colour resolution for the workshop and choose the
        # smallest supplied resolution for multichannel distant cargo maps.
        layers = dict(rgb=m.baseColorTexture, orm=m.metallicRoughnessTexture, normal=m.normalTexture)
        shape = min((im.size for im in layers.values() if im), key=lambda wh: wh[0]*wh[1])
        for role, im in layers.items():
            if im is not None:
                tex = key + '_' + role
                rgb = im.convert('RGB')
                if rgb.size != shape:
                    rgb = rgb.resize(shape, Image.Resampling.LANCZOS)
                rgb.save(ASSETS / (tex+'.png'), compress_level=2)
                maps[role] = tex
    return maps


def convert():
    """Preserve every instance except the redundant table and roller assembly."""
    import numpy as np
    import trimesh as tr
    from tables import _write_obj

    ASSETS.mkdir(exist_ok=True, parents=True)
    pose_file = SOURCE / '尺寸.json'
    visual_file = SOURCE / '独立环境.glb'
    collision_file = SOURCE / '静态碰撞.glb'
    inputs = [pose_file, visual_file, collision_file]
    pose = json.loads(pose_file.read_text())['robot_pose']
    # The survey has its floor at -1.31. The exported GLB already has Y=0
    # on the floor. The columns of rotation are forward, left, up in GLB.
    r = np.asarray(pose['rotation'])
    assert np.allclose(r.T@r, np.eye(3)) and np.linalg.det(r) > 0
    c = np.asarray(pose['translation_m'])
    c[1] = 0.
    transform = np.eye(4)
    transform[:3, :3] = r.T
    transform[:3, 3] = -r.T@c
    assert np.allclose((transform @ np.r_[c, 1.])[:3], 0)
    collision = tr.load(collision_file, process=False)
    info = dict(sources={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
                axes='K200 X forward, Y left, Z up, in metres',
                T_K200_from_environment_glb=transform.tolist(),
                replaced_prefixes=REPLACED, power_supply_and_plug_dy_m=POWER_DY,
                collision_filter='ground plane supplied by build.py, other parts selected by XY AABB distance and minimum height',
                collision_radius_m=COLLISION_RADIUS, colliders=_collisions(collision, transform))

    raw = visual_file.read_bytes()
    gltf = json.loads(raw[20:20+struct.unpack_from('<I', raw, 12)[0]])
    scene = tr.load(visual_file, process=False)
    materials = {}
    groups = defaultdict(list)
    omitted = 0
    for node in scene.graph.nodes_geometry:
        matrix, geom = scene.graph[node]
        item = scene.geometry[geom]
        if node.startswith(REPLACED):
            omitted += len(item.faces)
            continue
        T = transform @ matrix
        v = tr.transform_points(item.vertices, T)
        _place(node, v)
        n = item.vertex_normals @ np.linalg.inv(T[:3, :3])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        m = item.visual.material
        materials[m.name] = m
        uv = item.visual.uv if m.baseColorTexture is not None else None
        faces = item.faces if np.linalg.det(T[:3, :3]) > 0 else item.faces[:, ::-1]
        groups[m.name].append((v, n, faces, uv))
    info['materials'] = []
    for i, material in enumerate(gltf['materials']):
        name = material['name']
        if name not in groups:
            continue
        key = f'cell_{i:03}'
        parts = groups.pop(name)
        v = np.concatenate([p[0] for p in parts])
        origin = (v.min(0)+v.max(0))/2
        for p in parts:
            p[0][:] -= origin
        faces = _write_obj(ASSETS / (key+'.obj'), parts)
        pbr = material['pbrMetallicRoughness']
        color = np.array(pbr.get('baseColorFactor', [1., 1., 1., 1.]))
        rgba = np.where(color <= .0031308, 12.92*color, 1.055*color**(1/2.4)-.055)
        rgba[3] = color[3]
        info['materials'].append(dict(id=key, name=name, origin=origin.tolist(),
                                     triangles=faces, rgba=rgba.tolist(),
                                     emission=max(material.get('emissiveFactor', [0.])),
                                     metallic=pbr.get('metallicFactor', 1.),
                                     roughness=pbr.get('roughnessFactor', 1.),
                                     textures=_textures(key, materials[name])))
    assert not groups, list(groups)
    info['triangles'] = sum(p['triangles'] for p in info['materials'])
    info['removed_triangles'] = omitted
    assert info['triangles'] + omitted == 783361 and omitted > 0
    MANIFEST.write_text(json.dumps(info, ensure_ascii=False, indent=2)+'\n')
    print(info['triangles'], 'triangles,', len(info['materials']), 'materials,',
          len(info['colliders']), 'nearby collision parts')


if __name__ == '__main__':
    convert()

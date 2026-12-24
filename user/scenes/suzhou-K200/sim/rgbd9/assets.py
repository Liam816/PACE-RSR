"""Import nine metric RGB-D scans into the K200 asset tree.

Run from sim with ../.venv/bin/python -m rgbd9.assets [delivery].  Both the
visual GLB and collision OBJ use the fitted body centre, with Y up and +Z
towards the printed front.  Keep that origin, even for asymmetric bulges.
"""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import struct

import numpy as np
from PIL import Image

SIM = Path(__file__).resolve().parents[1]
DELIVERY = SIM.parent / 'data/rgbd9'
OUTPUT = SIM / 'work/rgbd9/assets'
IDS = ('3907b63a77', '46bad4dc37', '4866679359', '4ffebc7c01', '5f6f448eef',
       '68c2091137', '70a3522439', '79a06d1392', 'c8a5af8634')
MAPS = ('rgb', 'orm', 'normal')


def folder(i):
    if not 1 <= int(i) <= len(IDS):
        raise ValueError(f'Expected a carton number from 1 to 9, got {i!r}')
    return OUTPUT / f'{int(i):02d}'


def meta(i):
    return json.loads((folder(i) / 'meta.json').read_text())


def available(i, source=DELIVERY):
    """Do not silently keep another import when returning to the bundled scans."""
    ident = IDS[i-1]
    src = source / ident
    dst = folder(i)
    files = ('meta.json', 'shell.msh', *(f'{role}.png' for role in MAPS))
    if not all((dst / name).is_file() for name in files):
        return False
    info = meta(i)
    for key, name in [('glb_sha256', f'{ident}_精细建模.glb'),
                      ('obj_sha256', f'{ident}_多帧贴图_碰撞.obj')]:
        if hashlib.sha256((src/name).read_bytes()).hexdigest() != info[key]:
            return False
    spec = json.loads((src/'尺寸.json').read_text())
    return (info['id'] == ident and info['name'] == spec['brand_label'] and
            np.allclose(2 * half(i), spec['body_length_depth_height_m'], atol=6e-7))


def half(i):
    return np.asarray(meta(i)['half_m'])


def apply(root, i):
    """Replace the reference scan. The caller sets mass, pose and keyframes."""
    size = half(i)
    base = folder(i).relative_to(SIM)
    asset = root.find('asset')
    box = root.find(".//body[@name='carton']")
    for name in ('carton_labels', 'carton_staples', 'carton_sort_A7'):
        for parent, tag in ((box, 'geom'), (asset, 'mesh'), (asset, 'material'), (asset, 'texture')):
            entry = parent.find(f"{tag}[@name='{name}']")
            if entry is not None:
                parent.remove(entry)
    asset.find("mesh[@name='carton_shell']").set('file', str(base / 'shell.msh'))
    for role in MAPS:
        asset.find(f"texture[@name='carton_{role}']").set('file', str(base / f'{role}.png'))
    box.find("geom[@name='carton_collision']").set('size', ' '.join(f'{v:.12g}' for v in size))
    return size


def _zup(xyz):
    # A right-handed +90 degree rotation about X.
    return np.column_stack((xyz[:, 0], -xyz[:, 2], xyz[:, 1]))


def _collision(obj):
    lines = obj.read_text().splitlines()
    vertices = _zup(np.array([line.split()[1:] for line in lines if line.startswith('v ')], float))
    faces = np.array([line.split()[1:] for line in lines if line.startswith('f ')], int) - 1
    h = vertices.max(axis=0)
    if (vertices.shape != (8, 3) or faces.shape != (12, 3)
            or len(np.unique(vertices, axis=0)) != 8 or np.any(h <= 0)
            or faces.min() < 0 or faces.max() > 7):
        raise ValueError(f'Invalid cuboid {obj}')
    # A centred cuboid can be represented exactly using a native MJCF box.
    np.testing.assert_allclose(np.abs(vertices) - h, 0, atol=1e-10)
    a, b, c = vertices[faces].transpose(1, 0, 2)
    vol6 = (np.cross(b-a, c-a) * a).sum(1)
    if np.any(vol6 <= 0):
        raise ValueError(f'Unexpected winding {obj}')
    np.testing.assert_allclose(vol6.sum()/6, np.prod(2*h), rtol=1e-9)
    return h


def convert(i, source=DELIVERY):
    ident = IDS[i-1]
    src = source / ident
    obj = src / f'{ident}_多帧贴图_碰撞.obj'
    glb = src / f'{ident}_精细建模.glb'
    spec = json.loads((src / '尺寸.json').read_text())
    h = _collision(obj)
    np.testing.assert_allclose(2*h, spec['body_length_depth_height_m'], atol=6e-7)
    raw = glb.read_bytes()
    magic, version, length, size, chunk = struct.unpack_from('<4sIII4s', raw)
    if (magic, version, length, chunk) != (b'glTF', 2, len(raw), b'JSON'):
        raise ValueError(f'Expected binary glTF 2.0 in {glb}')
    info = json.loads(raw[20:20+size])
    blob = memoryview(raw)[28+size:]
    node, = info['nodes']
    if set(node) - {'mesh', 'name'}:
        raise ValueError(f'Unexpected node transform in {glb}')

    def view(index):
        v = info['bufferViews'][index]
        if v['buffer'] != 0 or 'byteStride' in v:
            raise ValueError('Expected tightly packed GLB data')
        p = v.get('byteOffset', 0)
        return blob[p:p+v['byteLength']]

    def array(index, kind, components):
        a = info['accessors'][index]
        if a['componentType'] != kind or 'sparse' in a:
            raise ValueError(f'Unexpected accessor in {glb}')
        dtype = {5126: '<f4', 5125: '<i4'}[kind]
        result = np.frombuffer(view(a['bufferView']), dtype, count=a['count']*components,
                               offset=a.get('byteOffset', 0)).reshape(-1, components)
        if not np.isfinite(result).all():
            raise ValueError(f'Invalid geometry in {glb}')
        return result

    prim, = info['meshes'][node['mesh']]['primitives']
    attr = prim['attributes']
    v = _zup(array(attr['POSITION'], 5126, 3))
    n = _zup(array(attr['NORMAL'], 5126, 3))
    uv = array(attr['TEXCOORD_0'], 5126, 2)
    tr = array(prim['indices'], 5125, 1).reshape(-1, 3)
    if (prim.get('mode', 4) != 4 or len(n) != len(v) or len(uv) != len(v)
            or tr.min() < 0 or tr.max() >= len(v) or uv.min() < 0 or uv.max() > 1
            or len(tr) != spec['fine_modeling_mesh']['triangles']):
        raise ValueError(f'Invalid triangle mesh in {glb}')
    np.testing.assert_allclose(np.linalg.norm(n, axis=1), 1, atol=1e-5)
    target = np.array(spec['fine_modeling_mesh']['extents_xyz_m'])[[0, 2, 1]]
    np.testing.assert_allclose(np.ptp(v, axis=0), target, atol=2e-7)
    np.testing.assert_allclose(v[:, 2].min(), -h[2], atol=1e-6)

    dst = folder(i)
    dst.mkdir(parents=True, exist_ok=True)
    with (dst / 'shell.msh').open('wb') as out:
        out.write(struct.pack('<4i', len(v), len(n), len(uv), len(tr)))
        # Binary MSH, GLB and the PSR shader all use a top-left image origin.
        for buf in (v, n, uv, tr):
            out.write(buf.tobytes())
    mat = info['materials'][prim['material']]
    pbr = mat['pbrMetallicRoughness']
    maps = pbr['baseColorTexture'], pbr['metallicRoughnessTexture'], mat['normalTexture']
    for name, ref in zip(MAPS, maps, strict=True):
        image = info['images'][info['textures'][ref['index']]['source']]
        with Image.open(BytesIO(view(image['bufferView']))) as im:
            if im.size != (3600, 2400):
                raise ValueError(f'Unexpected texture dimensions in {glb}')
            im.convert('RGB').save(dst / f'{name}.png', compress_level=1)

    data = dict(id=ident, name=spec['brand_label'], index=i, half_m=h.tolist(),
                visual_bounds_m=[v.min(axis=0).tolist(), v.max(axis=0).tolist()],
                triangles=len(tr), texture_wh=[3600, 2400],
                glb_sha256=hashlib.sha256(raw).hexdigest(),
                obj_sha256=hashlib.sha256(obj.read_bytes()).hexdigest())
    (dst / 'meta.json').write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    print(f'{i:02d}', ident, data['name'], 2*h, flush=True)


def verify(i):
    """Round-trip each generated scan through the actual K200 MJCF compiler."""
    import xml.etree.ElementTree as ET
    import mujoco as mj
    from turn_box import scene

    root = scene.calibrated_scene()
    size = apply(root, i)
    root.find('compiler').set('assetdir', str(SIM) + '/')
    m = mj.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    np.testing.assert_allclose(m.geom('carton_collision').size, size, atol=1e-10)
    k = m.mesh('carton_shell').id
    g, b = d.geom('carton_visual'), d.body('carton')
    v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k]+m.mesh_vertnum[k]]
    local = (v @ g.xmat.reshape(3, 3).T + g.xpos - b.xpos) @ b.xmat.reshape(3, 3)
    np.testing.assert_allclose([local.min(0), local.max(0)], meta(i)['visual_bounds_m'], atol=1e-7)
    np.testing.assert_equal(m.mesh_facenum[k], meta(i)['triangles'])
    with (folder(i) / 'shell.msh').open('rb') as stream:
        nv, nn, nt, _ = struct.unpack('<4i', stream.read(16))
        stream.seek(12*(nv+nn), 1)
        uv = np.fromfile(stream, '<f4', count=2*nt).reshape(nt, 2)
    np.testing.assert_array_equal(m.mesh_texcoord[m.mesh_texcoordadr[k]:m.mesh_texcoordadr[k]+nt], uv)
    for role in MAPS:
        with Image.open(folder(i) / f'{role}.png') as tex:
            buf = m.texture('carton_'+role).data.reshape(tex.height, tex.width, 3)
            np.testing.assert_array_equal(buf, np.asarray(tex))
    print(f'{i:02d} verified geometry, UVs and texture maps', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('delivery', nargs='?', type=Path, default=DELIVERY)
    parser.add_argument('--verify', action='store_true', help='Check existing scans without rewriting them')
    args = parser.parse_args()
    for number in range(1, len(IDS)+1):
        if args.verify:
            verify(number)
        else:
            convert(number, args.delivery)

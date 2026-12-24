"""Pack the compiled MJCF, textures and recorded rigid and elastic states into one offline HTML.

Usage: $PYTHON viewer.py
Uses the bundled JavaScript client. No Node installation or network is needed.
The browser reads recorded states without re-integrating the simulation.
"""
from io import BytesIO
import argparse
import base64
import gzip
import json
from pathlib import Path
import tempfile

import mujoco as mj
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent


def locations(folder):
    from build import SCENE, RESULTS
    return folder / SCENE.name, folder / RESULTS.relative_to(HERE)


class Archive:
    """All binary slices are little-endian, 4-byte aligned and accessed as typed arrays."""
    def __init__(self):
        self.data = BytesIO()

    def add(self, data):
        start = self.data.tell()
        n = self.data.write(data)
        self.data.write(b'\0' * (-n % 4))
        return [start, n]


def geometry(m, k, store):
    def span(name):
        attr = 'mesh_' + name
        start = getattr(m, attr + 'adr')[k]
        return slice(start, start + getattr(m, attr + 'num')[k])

    # MJCF can index position, normal and UV independently. WebGL needs a
    # distinct vertex for each tuple to preserve hard edges and UV seams.
    f = span('face')
    pos = m.mesh_vert[span('vert')]
    norm = m.mesh_normal[span('normal')]
    idx = [m.mesh_face[f].ravel(), m.mesh_facenormal[f].ravel()]
    sizes = [len(pos), len(norm)]
    uv = m.mesh_texcoord[span('texcoord')]
    if len(uv):
        idx.append(m.mesh_facetexcoord[f].ravel())
        sizes.append(len(uv))
    keys, inverse = np.unique(np.ravel_multi_index(idx, sizes), return_inverse=True)
    refs = np.unravel_index(keys, sizes)
    verts = pos[refs[0]].astype('<f4')
    normals = np.rint(np.clip(norm[refs[1]], -1., 1.) * 32767.).astype('<i2')
    index_type = '<u2' if len(keys) < 65536 else '<u4'
    desc = dict(p=store.add(verts), n=store.add(normals), f=store.add(inverse.astype(index_type)),
                wide=index_type == '<u4')
    if len(uv):
        desc['uv'] = store.add(uv[refs[2]].astype('<f4'))
    return desc


def texture(m, k, store):
    w, h, nc = (int(v[k]) for v in (m.tex_width, m.tex_height, m.tex_nchannel))
    start = m.tex_adr[k]
    pixels = m.tex_data[start:start+w*h*nc].reshape(h, w, nc)
    out = BytesIO()
    Image.fromarray(pixels if nc > 1 else pixels[..., 0]).save(out, format='PNG', compress_level=2)
    return store.add(out.getvalue())


def paint(m, i, textures, store):
    mid = int(m.geom_matid[i])
    rgba = m.geom_rgba[i]
    rough, metal, glow = .46, .08, 0.
    maps = {}
    if mid >= 0:
        if np.array_equal(rgba, [.5, .5, .5, 1.]):
            rgba = m.mat_rgba[mid]
        if m.mat_roughness[mid] >= 0:
            rough = float(m.mat_roughness[mid])
        if m.mat_metallic[mid] >= 0:
            metal = float(m.mat_metallic[mid])
        glow = float(m.mat_emission[mid])
        for name in ('RGB', 'NORMAL', 'ORM'):
            tid = int(m.mat_texid[mid, getattr(mj.mjtTextureRole, 'mjTEXROLE_' + name)])
            if tid >= 0:
                if tid not in textures:
                    textures[tid] = texture(m, tid, store)
                maps[name] = tid
    return dict(rgba=rgba.tolist(), rough=rough, metal=metal, glow=glow, **maps)


def pack_cups(m, a, q, store):
    """Use the native skin's rest mesh, weights and per-lip slide coordinates."""
    names = [f'{s}_{i:02}' for s in 'LR' for i in range(14)]
    plates = [m.body('suction_'+s).id for s in 'LR']
    common = dict(plates=plates, center=m.site('pad_L').pos.tolist())
    if mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, 'spring_L_00') < 0:
        # The original rigid CAD arrays are already in the regular mesh list.
        return dict(**common, rigid=True)

    import bellows
    lips = [m.body('lip_'+k).id for k in names]
    joints = [m.joint('spring_'+k).id for k in names]
    stems = m.jnt_bodyid[joints]
    stroke = float(m.jnt_range[joints[0], 1])
    assert stroke > 0 and np.allclose(m.jnt_range[joints], [0, stroke])
    assert np.array_equal(m.body_parentid[stems], np.repeat(plates, 14))
    if not np.array_equal(stems, lips):
        assert np.array_equal(m.body_parentid[lips], stems)
        assert np.allclose(m.body_pos[lips], 0)
    assert np.allclose(m.jnt_axis[joints], [-1, 0, 0])
    assert np.allclose(m.body_quat[np.r_[stems, lips]], [1, 0, 0, 0])
    rest = m.body_pos[stems].reshape(2, 14, 3)
    assert np.allclose(rest[0], rest[1])
    compression, sealed, force = a['compression'], a['sealed'], a['cup_force']
    assert compression.shape == sealed.shape == force.shape == (len(q), 2, 14)
    assert np.isfinite(compression).all() and np.isfinite(force).all()
    slide = q[:, m.jnt_qposadr[joints]].reshape(compression.shape)
    assert np.allclose(slide, compression, atol=1e-7)
    shear = 0.
    if mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, 'shearY_L_00') >= 0:
        ids = np.array([[m.joint('shear'+axis+'_'+k).id for axis in 'YZ'] for k in names])
        assert np.array_equal(m.jnt_bodyid[ids], np.repeat(np.array(lips)[:, None], 2, axis=1))
        assert np.allclose(m.jnt_axis[ids], np.eye(3)[1:])
        shear = float(m.jnt_range[ids[0, 0], 1])
        assert shear > 0 and np.allclose(m.jnt_range[ids], [-shear, shear])
        lateral = a['lateral']
        assert lateral.shape == (*compression.shape, 2)
        assert np.allclose(q[:, m.jnt_qposadr[ids]].reshape(lateral.shape), lateral, atol=1e-7)
        common['lateral'] = store.add(lateral.astype('<f4'))

    def shape(side):
        v, n, f, w = bellows.template(side)
        assert len(v) < 65536
        dv = np.zeros((3 if shear else 1, *v.shape), dtype='<f4')
        dn = np.zeros_like(dv)
        dv[0, :, 0] = -stroke * w
        # The cofactor matrix of the deformation gradient is linear in
        # the three slides. Morph the normals too, then normalize on GPU.
        length = bellows.FLARE - bellows.NECK
        folded = np.unique(f[np.ptp(w[f], axis=1) > 0])
        dn[0, folded, 1:] = -n[folded, 1:] * stroke / length
        if shear:
            bend = bellows.lateral_weights(w)
            slope = 6 * w * (1-w) / length  # d(smoothstep(w))/dx
            for axis in (1, 2):
                dv[axis, :, axis] = shear * bend
                dn[axis, :, 0] = -shear * slope * n[:, axis]
        return dict(v=store.add(v.astype('<f4')), n=store.add(n.astype('<f4')),
                    dv=[store.add(d) for d in dv], dn=[store.add(d) for d in dn],
                    f=store.add(f.astype('<u2')))

    green = m.material('k200_green').id
    return dict(**common, rest=rest[0].tolist(), stroke=stroke, shear=shear,
                rgba=m.mat_rgba[green].tolist(), rough=float(m.mat_roughness[green]),
                metal=float(m.mat_metallic[green]),
                shapes=[shape(s) for s in 'LR'],
                compression=store.add(compression.astype('<f4')),
                sealed=store.add(sealed.astype('u1')), valves=store.add(a['valves'].astype('u1')),
                force=store.add(force.astype('<f4')))


def events(a):
    """Seek to observed seal/release and the middle of each push."""
    items = []
    def add(i, title):
        items.append([int(i), title])

    sealed = np.flatnonzero(a['attached'])
    if len(sealed):
        release = int(sealed[-1]) + 1
        add(sealed[0], '吸附')
        xyz = a['qpos'][:, -7:-4]
        halfway = (xyz[release, 1] + xyz[0, 1]) / 2
        add(np.argmin(abs(xyz[:release, 1] - halfway)), '拉转')
        valve = np.flatnonzero(a['valves'][:release, 1]) if 'valves' in a else []
        if len(valve) and valve[-1] + 1 < release:
            add(valve[-1] + 1, '关阀')
        add(release, '释放')
        hits = a['hit']
        gap = round(.19 / float(a['time'][1]))

        def stroke(side, start, stop):
            indices = np.flatnonzero(hits[start:stop, side]) + start
            chunks = np.split(indices, np.flatnonzero(np.diff(indices) > gap) + 1)
            main = max(chunks, key=len)
            return int(main[len(main)//2]) if len(main) else None

        # Use the longest contact of each hand in sequence. Ignore the short
        # spring-back of the right bellows immediately after vacuum release.
        left = stroke(0, release + gap, len(hits))
        first = stroke(1, release + gap, left or len(hits))
        if first is not None:
            add(first, '右推')
        if left is not None:
            add(left, '左手压转')
            final = stroke(1, left, len(hits))
            if final is not None:
                add(final, '摆正')
    return items


def pack(folder, out):
    scene, results = locations(folder)
    m = mj.MjModel.from_xml_path(str(scene))
    d = mj.MjData(m)
    store, meshes, textures, visuals = Archive(), {}, {}, []
    with np.load(results / 'motion.npz') as a:
        q = a['qpos']
        dt = float(m.opt.timestep)
        assert q.shape == (len(a['time']), m.nq) and np.isfinite(q).all()
        assert np.allclose(a['time'], np.arange(len(q))*dt)
        d.qpos[:] = q[0]
        mj.mj_forward(m, d)
        for i in range(m.ngeom):
            if m.geom_group[i] != 1 or m.geom_type[i] != mj.mjtGeom.mjGEOM_MESH:
                continue
            k = int(m.geom_dataid[i])
            if k not in meshes:
                meshes[k] = geometry(m, k, store)
            mat = paint(m, i, textures, store)
            b = int(m.body_weldid[m.geom_bodyid[i]])
            # A geom can be attached below a fixed chain, e.g. each suction
            # plate is welded to wrist 7. Preserve the compiled frame exactly.
            R = d.xmat[b].reshape(3, 3).T
            p = R @ (d.geom_xpos[i] - d.xpos[b])
            rot = R @ d.geom_xmat[i].reshape(3, 3)
            visual = dict(name=m.geom(i).name, parent=b, k=k, p=p.tolist(), r=rot.ravel().tolist(), mat=mat)
            visuals.append(visual)
        cups = pack_cups(m, a, q, store)
        ids = sorted(({g['parent'] for g in visuals} | set(cups['plates'])) - {0})
        assert m.body('carton').id in ids
        # Keep every source state. At arbitrary seeks the viewer selects the
        # nearest recorded integration step, with no IK or contact interpolation.
        poses = np.empty((len(ids), len(q), 7), dtype='<f4')
        for step, sample in enumerate(q):
            d.qpos[:] = sample
            mj.mj_kinematics(m, d)
            poses[:, step, :3] = d.xpos[ids]
            poses[:, step, 3:] = d.xquat[ids]
        assert np.isfinite(poses).all()
        # Check that the browser's flattened hierarchy, including Float32
        # conversion, reproduces the original MJCF geom frames along the path.
        body_index = {b: i for i, b in enumerate(ids)}
        rotations = np.empty((len(ids), 9))
        marks = events(a)
        for step in sorted({0, len(q)-1, *(k for k, _ in marks)}):
            d.qpos[:] = q[step]
            mj.mj_forward(m, d)
            for j, quat in enumerate(poses[:, step, 3:].astype(float)):
                mj.mju_quat2Mat(rotations[j], quat/np.linalg.norm(quat))
            for g in visuals:
                if not g['parent']:
                    continue
                j = body_index[g['parent']]
                rot = rotations[j].reshape(3, 3)
                geo = d.geom(g['name'])
                assert np.max(abs(poses[j, step, :3] + rot @ g['p'] - geo.xpos)) < 1e-6
                assert np.max(abs(rot @ np.reshape(g['r'], (3, 3)) - geo.xmat.reshape(3, 3))) < 1e-6
        states = {b: store.add(v) for b, v in zip(ids, poses)}
        yaw = store.add(a['yaw'].astype('<f4'))
        attached = store.add(a['attached'].astype('u1'))
        contact = store.add(((a['hit'][:, 0]>0)*1 + (a['hit'][:, 1]>0)*2).astype('u1'))
        xyz = q[:, -7:-4]
        work = (xyz.min(0) + xyz.max(0)) / 2
        # Both recessed handles share the forward extreme. Anchor the tick
        # on the one facing the smooth deck, not on the roller-rack side.
        def world_vertices(i):
            k = int(m.geom_dataid[i])
            start = m.mesh_vertadr[k]
            v = m.mesh_vert[start:start+m.mesh_vertnum[k]]
            return v @ d.geom_xmat[i].reshape(3, 3).T + d.geom_xpos[i]

        deck = world_vertices(m.geom('table_transfer_01').id)
        vertices = np.concatenate([world_vertices(i) for i in range(m.ngeom)
                                   if m.geom(i).name.startswith('k200_Chassis_Link_')])
        x0 = vertices[:, 0].max()
        handles = vertices[vertices[:, 0] > x0 - 1e-6]
        _, y0, z0 = handles[np.argmin(abs(handles[:, 1] - deck[:, 1].mean()))]
        ref = json.loads((folder/'assets/k200/rig.json').read_text())['chassis_front_x_m']
        assert abs(x0 - ref) < 1e-5, (x0, ref)
        assert deck[:, 1].min() < y0 < deck[:, 1].max()
        x1, z1 = deck[:, 0].min(), deck[:, 2].max()
        meta = dict(meshes=meshes, textures=textures, instances=visuals, poses=states,
                    dt=dt, count=len(q), yaw=yaw, attached=attached, contact=contact,
                    carton=m.body('carton').id, boxHalf=m.geom('carton_collision').size.tolist(),
                    work=work.tolist(), marks=marks, cups=cups,
                    clearance=[x0, x1, y0, z0, z1])
    print(f'{len(visuals)} meshes, {len(textures)} textures, {len(ids)} moving bodies, '
          f'{len(q)} samples, gap {x1 - x0:.6f} m', marks, flush=True)
    (out/'index.json').write_text(json.dumps(meta, separators=(',', ':'), allow_nan=False))
    with gzip.GzipFile(filename=str(out/'data.gz'), mode='wb', compresslevel=3, mtime=0) as f:
        f.write(store.data.getbuffer())


def write_html(archive, output):
    vendor = HERE / 'vendor'
    license_text = (vendor / 'three.LICENSE').read_text(encoding='utf-8')
    js = (vendor / 'viewer.bundle.js').read_text(encoding='utf-8').replace('</script', r'<\/script')
    meta = (archive / 'index.json').read_text(encoding='utf-8').replace('<', r'\u003c')
    with tempfile.TemporaryDirectory(dir=output.parent) as staging:
        temp = Path(staging) / 'index.html'
        with temp.open('wb') as f, (archive / 'data.gz').open('rb') as data:
            f.write((HERE / 'viewer.html').read_bytes())
            f.write(f'<!-- Three.js\n{license_text} -->\n'.encode())
            f.write(f'<script type="application/json" id="info">{meta}</script>'.encode())
            f.write(b'<script type="application/octet-stream" id="archive">')
            # Whole triples avoid padding anywhere except at the end.
            while chunk := data.read(3 * 131072):
                f.write(base64.b64encode(chunk))
            f.write(f'</script><script>{js}</script></body></html>'.encode())
        temp.replace(output)
    print(output, output.stat().st_size, 'bytes', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', type=Path, default=HERE, help='simulation directory with scenes, assets and results')
    parser.add_argument('--output', type=Path, help='defaults to the HTML next to the selected motion.npz')
    args = parser.parse_args()
    if args.output is None:
        args.output = locations(args.folder)[1] / 'index.html'
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(prefix='viewer-') as temp:
        pack(args.folder.resolve(), Path(temp))
        write_html(Path(temp), args.output)

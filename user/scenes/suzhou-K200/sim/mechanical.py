"""Rig the delivered K200 GLB to the fixed URDF arms, preserving its product datum.

Run 'python mechanical.py --shoulder .94' to extract the assets again. The rig
does not require Blender or the construction scripts. Source positions are in
metres. The captured arm angles provide a bind pose, not a motion prescription.
"""
from collections import defaultdict
from pathlib import Path
import argparse
import hashlib
import json
import struct
import xml.etree.ElementTree as ET

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial.transform import Rotation


HERE = Path(__file__).resolve().parent
SOURCE = HERE / 'assets' / 'sources' / 'k200'
OUTPUT = HERE / 'assets' / 'k200'
MANIFEST = OUTPUT / 'rig.json'
CAPTURE_HEIGHT = 1.324
CHASSIS = 'Chassis_Link'
CARRIAGE = 'Lift'


def xyz(a):
    return ' '.join(f'{x:.12g}' for x in a)


def reference_frames(cal):
    """Using the calibrated angles, evaluate the actual URDF, including the 75 mm datum."""
    root = ET.parse(HERE/'robot.urdf')
    T = np.array(cal['T_product_from_reference_arms_only'])
    T[2, 3] += .075
    world = {CHASSIS: T}
    fit = cal['fit']
    for j in root.findall('joint'):
        origin = j.find('origin')
        link = j.find('child').get('link')
        dx = np.eye(4)
        dx[:3, 3] = np.fromstring(origin.get('xyz'), sep=' ')
        rot = Rotation.from_euler('xyz', np.fromstring(origin.get('rpy'), sep=' '))
        if j.get('type') != 'fixed':
            name = j.get('name')
            angle = fit['arm'][name[-1]]['angles_deg'][int(name[5])-1]
            axis = np.fromstring(j.find('axis').get('xyz'), sep=' ')
            rot *= Rotation.from_rotvec(np.deg2rad(angle) * axis)
        dx[:3, :3] = rot.as_matrix()
        world[link] = world[j.find('parent').get('link')] @ dx

    errors = {}
    for side, data in fit['arm'].items():
        pad = world['TCP_Link_'+side] @ np.r_[fit['pad_center_in_TCP_m'], 1.]
        errors[side] = np.linalg.norm(pad[:3] - data['pad_array_center_m'])
        assert errors[side] < 1e-8
        assert np.allclose(world['TCP_Link_'+side][:3,0], data['normal'], atol=1e-8)
    world[CHASSIS] = np.eye(4)
    world[CARRIAGE] = np.eye(4)
    return world, errors


def pieces(v, faces, parts):
    """Weld sharp-edge splits for *identification only*. Retain all GLB vertex normals."""
    if len({p['part'] for p in parts}) == 1 and parts[0]['part'] not in {
        'Drag link', 'Link pin', 'Cable carrier core'
    }:
        yield parts[0]['part'], faces
        return
    _, ids = np.unique(v, axis=0, return_inverse=True)
    f = ids[faces]
    graph = coo_matrix((np.ones(f.size), (f.ravel(), np.roll(f,1,axis=1).ravel())))
    count, region = connected_components(graph, directed=False)
    # The two sides of the shoulder clevis touch along the ridge of its neck.
    rows = [(p['part'], np.array(p['xyz_bounds_m'])) for p in parts]
    forks = [b for name,b in rows if name == 'Shoulder clevis']
    if len(forks) == 2 and count == len(rows)-1:
        rows = [(name,b) for name,b in rows if name != 'Shoulder clevis']
        rows.append(('Shoulder clevis', np.array([np.min(forks,axis=(0,1)), np.max(forks,axis=(0,1))])))
    assert count == len(rows), (count, len(rows), parts[0])
    labels = region[f[:,0]]
    for i in range(count):
        ff = faces[labels == i]
        vv = v[ff.ravel()]
        bb = np.array([vv.min(0),vv.max(0)])
        error = [np.max(np.abs(b-bb)) for _,b in rows]
        j = int(np.argmin(error))
        assert error[j] < 2e-6, (bb,rows[j])
        name,_ = rows.pop(j)
        yield name, ff


def anchor(group, name):
    if group.startswith(('06', '07')):
        return CARRIAGE
    if group.startswith('05') and name in {
        'Linear truck', 'Carriage seals', 'Lifting plate', 'Ball nut', 'Nut bracket',
        'Moving receiver', 'Arm support tab', 'Carrier return'
    }:
        return CARRIAGE
    if not group.startswith('Arm '):
        return CHASSIS
    side, part = group[4], group[8:]
    if part == 'vacuum tool':
        return 'TCP_Link_' + side
    if part == 'tubing':
        # The rigid bulkhead fittings remain on the shoulder. A hose that
        # spans seven joints must not be attached rigidly to the wrist.
        return None if name in ('PU air line','Line marker') else 'Base_' + side
    if part == 'shoulder':
        return ('Link1_' if name.startswith(('Shoulder rotor', 'Shoulder pivot', 'Shoulder spacer'))
                else 'Base_') + side
    if part == 'upper':
        return ('Link2_' if name.startswith('Shoulder clevis') else 'Link3_') + side
    if part == 'forearm':
        return ('Link4_' if name.startswith('Elbow clevis') else 'Link5_') + side
    assert part == 'wrist', part
    return ('Link6_' if name in ('Wrist swivel','Wrist seal','Pitch pin','Crank pin') else 'Link7_') + side


def reroute_chain(name, v, dz):
    """Each U-bend travels half the lift distance; redistribute the 39 straight links.

    The ladder, receiver and side sensors stay fixed. The two straight rubber
    cable bundles change their exposed lengths. The individual chain links and
    pins move rigidly. Dimensions below come from k200/src/body.py::carrier.
    """
    if name not in ('Drag link','Link pin','Cable carrier core','Chain harness') or abs(dz)<1e-10:
        return
    base = .839
    x0, x1 = -.056, .063
    top0, top1 = 1.252, 1.281
    newbase = base + dz*.5
    if name == 'Chain harness':
        v[:,2] += dz*.5
        return
    center = (v.min(0) + v.max(0))*.5
    R = Rotation.from_euler('z', .01).as_matrix()
    spindle = np.array([.216,.471,0.]) - .230 * R[:,0]
    x,_,z = R.T @ (center - spindle)
    if name == 'Cable carrier core':
        top = top0 if x < 0 else top1
        newtop = top0 if x < 0 else top1 + dz
        v[:,2] = newbase - .003 + (v[:,2]-base+.003)*(newtop-newbase+.006)/(top-base+.006)
        return
    if z < base + .00001:  # ten curved links per side
        v[:,2] += dz*.5
        return
    # Map old indices in order from the fixed receiver down to the loop,
    # then from the loop back to the moving receiver.
    index = round(19*(top0-z)/(top0-base)) if x < 0 else 18 + round(20*(z-base)/(top1-base))
    count = round((top0-newbase)/.022)
    assert 0 < count < 39 and 0 <= index < 39
    if index < count:
        target = top0 - index*(top0-newbase)/count
        newx = x0
    else:
        target = newbase + (index-count+1)*(top1+dz-newbase)/(39-count)
        newx = x1
    v += R[:,0] * (newx-x)
    v[:,2] += target-z


def pbr_materials(glb):
    # Read linear values before any 8-bit conversion performed by importers.
    tree = json.loads(glb[20:20 + struct.unpack_from('<I',glb,12)[0]])
    out = {}
    for m in tree['materials']:
        p = m['pbrMetallicRoughness']
        color = np.array(p['baseColorFactor'][:3])
        rgb = np.where(color < .0031308, 12.92*color, 1.055*color**(1/2.4)-.055)
        out[m['name']] = dict(rgba=xyz([*rgb,1.]), metallic=str(p['metallicFactor']),
                              roughness=str(p['roughnessFactor']),
                              emission='.34' if 'emissiveFactor' in m else '0')
    return out


def _write_obj(file, pieces):
    vertices, normals, faces = [], [], []
    offset = 0
    for v,n,f in pieces:
        vertices.append(v)
        normals.append(n)
        faces.append(f + offset)
        offset += len(v)
    v, n, f = np.vstack(vertices), np.vstack(normals), np.vstack(faces)
    with file.open('w') as stream:
        stream.write('# K200 | metres | local to corresponding MJCF body\n')
        np.savetxt(stream,v,fmt='v %.10g %.10g %.10g')
        np.savetxt(stream,n,fmt='vn %.8g %.8g %.8g')
        np.savetxt(stream,np.repeat(f+1,2,axis=1),fmt='f %i//%i %i//%i %i//%i')
    return v,len(f)


def _assemble(asset, bodies, manifest, rig=None):
    folder = OUTPUT if rig is None else rig
    for k in sorted({p['material'] for p in manifest['meshes']}):
        ET.SubElement(asset,'material',name='k200_'+k,**manifest['materials'][k])
    for row in manifest['meshes']:
        key = row['name']
        ET.SubElement(asset,'mesh',name=key,file=str(folder.relative_to(HERE)/(key+'.obj')),inertia='shell')
        ET.SubElement(bodies[row['body']],'geom',name=key,mesh=key,type='mesh',
                      material='k200_'+row['material'],mass='0',group='1',contype='0',conaffinity='0')


def verify(manifest, frames, vertices):
    """Independent MJCF compile and vertex readback in the bind pose, after fitting the lift."""
    import mujoco as mj
    from scipy.spatial import cKDTree
    root = ET.Element('mujoco')
    asset = ET.SubElement(root,'asset')
    world = ET.SubElement(root,'worldbody')
    bodies = {}
    for body in sorted({r['body'] for r in manifest['meshes']}):
        T = frames[body].copy()
        if body != CHASSIS:
            T[2,3] += manifest['lift_delta_m']
        q = np.roll(Rotation.from_matrix(T[:3,:3]).as_quat(),1)
        bodies[body] = ET.SubElement(world,'body',name=body,pos=xyz(T[:3,3]),quat=xyz(q))
    _assemble(asset, bodies, manifest)
    for node in asset.findall('mesh'):
        node.set('file',str(HERE/node.get('file')))
    m = mj.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))
    d = mj.MjData(m)
    mj.mj_forward(m,d)
    error = 0.
    for r in manifest['meshes']:
        key = r['name']
        k = m.mesh(key).id
        start = m.mesh_vertadr[k]
        V = m.mesh_vert[start:start+m.mesh_vertnum[k]]
        assert m.mesh_facenum[k] == r['triangles']
        g = d.geom(key)
        actual = V @ g.xmat.reshape(3,3).T + g.xpos
        T = frames[r['body']]
        expected = vertices[key] @ T[:3,:3].T + T[:3,3]
        if r['body'] != CHASSIS:
            expected[:,2] += manifest['lift_delta_m']
        e = np.max(cKDTree(actual).query(expected)[0])
        error = max(error,e)
        assert e < 2e-6, (key,e)
    return error


def build_assets(dz):
    import trimesh
    OUTPUT.mkdir(parents=True, exist_ok=True)
    source = SOURCE / '精细建模.glb'
    glb = source.read_bytes()
    cal = json.loads((HERE/'calibration.json').read_text())
    assert cal['urdf_sha256'] == hashlib.sha256((HERE/'robot.urdf').read_bytes()).hexdigest()
    frames, errors = reference_frames(cal)
    parts = defaultdict(list)
    for p in json.loads((SOURCE/'零件明细.json').read_text()):
        parts[p['group']+' / '+p['material']].append(p)
    original = trimesh.load(source,process=False)
    batches = defaultdict(list)
    front = -np.inf
    omitted = 0
    max_inverse_error = 0.
    # Link 5 and link 7 covers are cosmetically clocked for the still scan
    # in arms.py::trim_frame. Re-seat their clevises on the actual J6/J7 axes.
    clock = {'Link5': Rotation.from_euler('z',90,degrees=True).as_matrix(),
             'Link7': Rotation.from_euler('y',-90,degrees=True).as_matrix()}
    for node in sorted(original.graph.nodes_geometry):
        group,material = node.split(' / ')
        transform,key = original.graph[node]
        assert np.array_equal(transform,np.eye(4))
        mesh = original.geometry[key]
        v = np.asarray(mesh.vertices)[:,[0,2,1]] * [1,-1,1]
        n = np.asarray(mesh.vertex_normals)[:,[0,2,1]] * [1,-1,1]
        if group.startswith('01'):
            front = max(front, float(v[:,0].max()))
        if (group.startswith('Arm ') and 'vacuum tool' not in group) or group.startswith('05'):
            components = pieces(v, mesh.faces, parts[node])
        else:
            components = [(None,mesh.faces)]
        for label,f in components:
            body = anchor(group,label)
            if body is None:
                omitted += len(f)
                continue
            ids,ff = np.unique(f.ravel(),return_inverse=True)
            T = frames[body]
            lv = (v[ids]-T[:3,3]) @ T[:3,:3]
            ln = n[ids] @ T[:3,:3]
            inverse_error = np.max(abs(lv@T[:3,:3].T+T[:3,3]-v[ids]))
            max_inverse_error = max(max_inverse_error,inverse_error)
            if group.startswith('05'):
                reroute_chain(label, lv, dz)
            trim = clock.get(body.split('_')[0])
            if trim is not None:
                lv = lv @ trim.T
                ln = ln @ trim.T
            batches[body,material].append((lv,ln,ff.reshape(-1,3)))
    manifest = dict(
        source=source.relative_to(HERE).as_posix(), sha256=hashlib.sha256(glb).hexdigest(),
        urdf_sha256=cal['urdf_sha256'], chassis_front_x_m=front,
        lift_delta_m=dz, shoulder_z_m=CAPTURE_HEIGHT+dz, pad_fk_error_m=errors,
        bind_pose_max_inverse_error_m=max_inverse_error,
        adjustments=['Carriage, shoulder bridge and head shift with the lift. Cable chain bends move by half the lift travel.',
                     'Align Link5 cover +90 deg around local Z and Link7 fork -90 deg around local Y to match J6 and J7 axes.',
                     'Omit static free-spanning PU air lines and markers on both arms. Rigid fittings remain.'],
        omitted_hose_triangles=omitted, materials=pbr_materials(glb), meshes=[])
    vertices = {}
    for (body, material), chunks in sorted(batches.items()):
        name = 'k200_'+body+'_'+material
        vertices[name], count = _write_obj(OUTPUT/(name+'.obj'),chunks)
        manifest['meshes'].append(dict(body=body,material=material,name=name,triangles=count))
    manifest['triangles'] = sum(r['triangles'] for r in manifest['meshes'])
    assert manifest['triangles'] + omitted == 631572
    manifest['mjcf_vertex_readback_error_m'] = verify(manifest,frames,vertices)
    MANIFEST.write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n')
    print('K200:',len(batches),'meshes,',manifest['triangles'],'triangles,',
          'chassis front',front,'m, max readback error',manifest['mjcf_vertex_readback_error_m'],'m')
    return manifest


def add_visuals(asset,bodies,*,rig=None):
    dz = float(bodies[CARRIAGE].get('pos','0 0 0').split()[2])
    path = MANIFEST if rig is None else rig/'rig.json'
    manifest = json.loads(path.read_text()) if path.exists() else None
    if manifest is None or abs(manifest['lift_delta_m'] - dz) > 1e-8:
        if rig is not None:
            raise ValueError(f'Rig missing or incompatible with lift height: {path}')
        manifest = build_assets(dz)
    _assemble(asset,bodies,manifest,rig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--shoulder',type=float,default=.94,help='Fixed shoulder height in metres')
    mode.add_argument('--capture',action='store_true',help='Rebuild the recording rig at 1.324 m')
    args = parser.parse_args()
    if args.capture:
        OUTPUT = HERE / 'assets' / 'k200_capture'
        MANIFEST = OUTPUT / 'rig.json'
    build_assets(0.0 if args.capture else args.shoulder - CAPTURE_HEIGHT)

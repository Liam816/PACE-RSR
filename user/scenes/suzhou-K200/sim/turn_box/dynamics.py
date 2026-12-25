"""Seeded packed cartons. SI units. Engineering priors pending SKU measurements."""
from itertools import product
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from build import SEAM

VERSION = 'packed_v1'
MASS_RANGE = (13.5, 16.5)
CELLS = np.array(list(product((-1., 1.), repeat=3)))


def seed(*parts):
    return int(np.random.SeedSequence([200, *parts]).generate_state(1)[0])


def sample(half, key):
    """Eight unequal cuboid loads inside a hollow corrugated shell."""
    rng = np.random.default_rng(key)
    mass = rng.uniform(*MASS_RANGE)
    shell = rng.uniform(.45, .85)
    inner = half - .005
    locations = CELLS*inner/2
    weights = rng.uniform(.71, 1.29, len(locations))
    weights *= (mass-shell)/weights.sum()
    com = weights@locations/mass

    def block(h):
        return np.diag((h@h-h*h)/3)

    def shift(r):
        return (r@r)*np.eye(3)-np.outer(r, r)

    # Difference of two constant-density solids at the geometric centre.
    v, u = np.prod(half), np.prod(inner)
    tensor = shell*((v*block(half)-u*block(inner))/(v-u)+shift(com))
    for weight, pos in zip(weights, locations):
        tensor += weight*(block(inner/2)+shift(pos-com))
    principal, axes = np.linalg.eigh(tensor)
    if np.linalg.det(axes)<0:
        axes[:, 2] *= -1
    if (np.any(abs(com)>=inner) or principal[0]<=0 or principal[2]>=principal[:2].sum()
            or not np.isclose(weights.sum()+shell, mass)):
        raise ValueError('Invalid packing')
    quat = np.roll(Rotation.from_matrix(axes).as_quat(), 1)
    return dict(model=VERSION, seed=int(key), measured=False, mass_kg=float(mass),
                shell_kg=float(shell), cells_kg=weights.tolist(), half_m=half.tolist(),
                com_m=com.tolist(), inertia_kg_m2=tensor.tolist(),
                principal_kg_m2=principal.tolist(), axes_wxyz=quat.tolist(),
                steel_mu=float(rng.uniform(.18, .22)), rollers_mu=float(rng.uniform(.145, .18)),
                cup_mu=float(rng.uniform(.96, 1.14)), seal_mu=float(rng.uniform(.66, .72)),
                pressure_pa=float(rng.uniform(43500, 46500)), fill_s=float(rng.uniform(.009, .011)))


def apply(root, key):
    if key is None:
        return
    carton = root.find(".//body[@name='carton']")
    collision = carton.find("geom[@name='carton_collision']")
    d = sample(np.fromstring(collision.get('size'), sep=' '), key)
    if carton.find('inertial') is not None:
        raise ValueError('Carton already loaded')
    collision.set('mass', '0')
    def vec(k):
        return ' '.join(map(str,d[k]))
    ET.SubElement(carton, 'inertial', mass=str(d['mass_kg']), pos=vec('com_m'),
                  diaginertia=vec('principal_kg_m2'), quat=vec('axes_wxyz'))
    for g in root.iter('geom'):
        name = g.get('name', '')
        if name == 'table_surface' or name.startswith('cup_'):
            mu = d['steel_mu' if name == 'table_surface' else 'cup_mu']
            g.set('friction', ' '.join([str(mu), *g.get('friction').split()[1:]]))
    custom = root.find('custom')
    if custom is None:
        custom = ET.SubElement(root, 'custom')
    fields = ('seed','steel_mu','rollers_mu','seal_mu','pressure_pa','fill_s')
    ET.SubElement(custom, 'numeric', name=VERSION, data=' '.join(str(d[k]) for k in fields))


def parameters(m):
    index = mj.mj_name2id(m, mj.mjtObj.mjOBJ_NUMERIC, VERSION)
    if index >= 0:
        return m.numeric(index).data.copy()


def _inertia_tensor(axes_wxyz, principal):
    rotation = Rotation.from_quat(np.roll(axes_wxyz, -1)).as_matrix()
    return (rotation * principal) @ rotation.T


def describe(m):
    params = parameters(m)
    box = m.body('carton')
    if params is None:
        if not np.isclose(box.mass[0], 15.):
            raise ValueError('Missing packed-carton parameters')
        return None
    d = sample(m.geom('carton_collision').size, int(params[0]))
    inertia = _inertia_tensor(box.iquat, box.inertia)
    cups = [m.geom(i) for i in range(m.ngeom) if m.geom(i).name.startswith('cup_')]
    floor, carton = m.geom('table_surface'), m.geom('carton_collision')
    if len(cups)!=28 or min([g.priority[0] for g in cups]+[floor.priority[0]]) <= carton.priority[0]:
        raise ValueError('Contact priority masks the sampled friction')
    for observed, expected in (
        (box.mass[0],d['mass_kg']), (box.ipos,d['com_m']), (inertia,d['inertia_kg_m2']),
        ([g.friction[0] for g in cups], d['cup_mu']),
        (params, [d[k] for k in ('seed','steel_mu','rollers_mu','seal_mu','pressure_pa','fill_s')])
    ):
        np.testing.assert_allclose(observed, expected, rtol=1e-10, atol=1e-12)
    return d


def metadata(m):
    d = describe(m)
    if d is None:
        return dict(mass_kg=15., mass_source='assumed uniform load, turn_box.heavy')
    return dict(mass_kg=d['mass_kg'], mass_source=VERSION, dynamics=d)


def _matches_sample(d, expected):
    # BLAS reductions and the eigensolver can differ across CPU platforms.
    # Keep every random draw, dimension and control parameter exact.
    derived = {'com_m', 'inertia_kg_m2', 'principal_kg_m2', 'axes_wxyz'}
    if d.keys() != expected.keys() or any(d[k] != expected[k] for k in d.keys() - derived):
        return False

    def close(a, b):
        return np.allclose(a, b, rtol=0, atol=1e-12)

    for key in derived:
        value = np.asarray(d[key])
        if (value.shape != np.shape(expected[key]) or value.dtype.kind not in 'fiu'
                or not np.isfinite(value).all()):
            return False
        if key != 'axes_wxyz' and not close(value, expected[key]):
            return False

    # Eigenvectors can independently change sign subject to a right-handed
    # basis. Compare the physical tensor, including orientation, in box axes.
    if not close(np.linalg.norm(d['axes_wxyz']), 1.):
        return False
    tensor = _inertia_tensor(d['axes_wxyz'], d['principal_kg_m2'])
    return close(tensor, d['inertia_kg_m2']) and close(tensor, expected['inertia_kg_m2'])


def verify(folder, row):
    from . import leak
    root = ET.parse(folder/'scene.xml')
    leak.verify(root, row)
    d = row.get('dynamics')
    if d is None:
        if row['mass_kg'] != 15 or root.find(
                f".//numeric[@name='{VERSION}']") is not None:
            raise ValueError('Missing dynamics metadata')
        return
    collision = root.find(".//body[@name='carton']/geom[@name='carton_collision']")
    if collision is None:
        raise ValueError('Missing carton collision geometry')
    expected = sample(np.fromstring(collision.get('size'), sep=' '), d['seed'])
    if row['mass_kg'] != d['mass_kg'] or not _matches_sample(d, expected):
        raise ValueError('Stale dynamics metadata')
    numeric = root.find(f".//numeric[@name='{VERSION}']")
    if numeric is None:
        raise ValueError('Missing dynamics settings in scene.xml')
    body = root.find(".//body[@name='carton']/inertial")
    if body is None or float(body.get('mass')) != d['mass_kg']:
        raise ValueError('Carton mass mismatch')
    for node, attr, ref in (
        (numeric, 'data', [d[k] for k in ('seed','steel_mu','rollers_mu','seal_mu','pressure_pa','fill_s')]),
        (body, 'pos', d['com_m']), (body, 'diaginertia', d['principal_kg_m2']),
        (body, 'quat', d['axes_wxyz'])
    ):
        if not np.array_equal(np.fromstring(node.get(attr), sep=' '), ref):
            raise ValueError(f'Changed dynamics field {attr}')
    for geom in root.iter('geom'):
        name = geom.get('name', '')
        if name == 'table_surface' or name.startswith('cup_'):
            if float(geom.get('friction').split()[0]) != d['steel_mu' if name=='table_surface' else 'cup_mu']:
                raise ValueError(f'Changed friction on {name}')


def surface_mu(params, qpos, half):
    # Effective scalar sliding friction on one continuous contact slab.
    # Approximate the load fraction by overlap along the conveyor. This
    # avoids extra seam edges and duplicate contacts when straddling it.
    w,x,y,z = qpos[-4:]
    extent = abs(2*(x*y+w*z))*half[0]+abs(1-2*(x*x+z*z))*half[1]+abs(2*(y*z-w*x))*half[2]
    fraction = min(1.,max(0., .5+(qpos[-6]-SEAM)/(2*extent)))
    return params[2]+fraction*(params[1]-params[2])

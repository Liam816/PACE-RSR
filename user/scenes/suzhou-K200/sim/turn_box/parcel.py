"""The same scanned carton, with one address label and a distributed 15 kg load."""
from functools import lru_cache

import numpy as np

from build import D, sub
from onboard import pose
from .vision import project, world


MASS_KG = 15.
TAG = 'carton_sort_A7'
SHELL = 'turn_box/parcel15/shell.msh'
# The 145 x 95 mm sticker uses the A7 topology and UVs. Each mesh conforms
# to its scanned panel, with 0.42 mm clearance and its middle 12 mm above Z=0.
FACES = {'+X': ('xp', [1,0,0]), '-X': ('xn', [-1,0,0]),
         '+Y': ('yp', [0,1,0]), '-Y': ('yn', [0,-1,0])}


@lru_cache(None)
def _points(path):
    with (D/path).open('rb') as f:
        nv = int(np.fromfile(f,dtype='<i4',count=4)[0])
        return np.fromfile(f,dtype='<f4',count=nv*3).reshape(nv,3)


def _mesh(face):
    return 'turn_box/parcel15/' + FACES[face][0] + '.msh'


def target(face):
    """World Y and yaw that orient the specified label toward the robot."""
    return (.482 if face == '-Y' else .477), {'+X':180., '-X':0., '+Y':90., '-Y':-90.}[face]


def alignment_error(q, face):
    """Signed Y and world heading errors. A half turn exposes the opposite face."""
    center, heading = target(face)
    w,x,y,z = q[-4:]
    yaw = np.degrees(np.arctan2(2*(w*z+x*y), 1.-2*(y*y+z*z)))
    return float(q[-6]-center), float((yaw-heading+180.)%360.-180.)


def label(face):
    """Label metadata in carton coordinates for vision.quad and visibility."""
    v = _points(_mesh(face))
    return dict(code='A7', source='synthetic', face=face, normal=list(FACES[face][1]),
                center=v[len(v)//2].tolist(), size=[.145,.095])


def apply(root, face):
    """Replace the six address overlays and load the box before MJCF compilation."""
    mesh = _mesh(face)
    asset = root.find('asset')
    box = root.find(".//body[@name='carton']")
    box.remove(box.find("geom[@name='carton_labels']"))
    asset.remove(asset.find("mesh[@name='carton_labels']"))
    # Same scanned shell and texture atlas. Only the UVs on +Y, -Y and -X
    # change, to avoid the blank rectangles underneath the six old stickers.
    asset.find("mesh[@name='carton_shell']").set('file',SHELL)
    # MJCF infers the full uniform-box inertia from this sole massive geom.
    # Using the original collision dimensions keeps all contacts unchanged.
    box.find("geom[@name='carton_collision']").set('mass',str(MASS_KG))
    sub(asset,'texture',name=TAG,type='2d',file='turn_box/parcel15/sort.png')
    mat = sub(asset,'material',name=TAG,specular=.055,shininess=.15,roughness=.86,metallic=0)
    sub(mat,'layer',role='rgb',texture=TAG)
    sub(asset,'mesh',name=TAG,file=mesh,inertia='shell')
    sub(box,'geom',name=TAG,type='mesh',mesh=TAG,material=TAG,group=1,
        mass=0,contype=0,conaffinity=0)
    return root


@lru_cache(None)
def _vertices(face):
    return np.vstack([_points(SHELL),_points('assets/carton/staples.msh'),
                      _points(_mesh(face))])


def bounds(d, face):
    """Use only the visible geometry that is present on this carton."""
    uv = project(pose(d,'head'),world(d,_vertices(face)))
    return np.array([uv.min(0),uv.max(0)])

"""Move a recorded waybill between side islands of one RGB-D texture atlas.

All UVs, shell geometry, normals of the mesh and the collision box stay fixed.
The source and destination have the same metric pixel size. Use the opposite
repeat of the printed carton to clear the old label (never the source GLB).
Both cameras read the new material from the same MJCF file.
"""
import hashlib
from pathlib import Path
import tempfile

import cv2
import numpy as np

from . import assets


NORMAL = {'+X': (1,0,0), '-X': (-1,0,0), '+Y': (0,1,0), '-Y': (0,-1,0)}
YAW = {'+X': 180., '-X': 0., '+Y': 90., '-Y': -90.}


def normal(face):
    if face not in NORMAL:
        raise ValueError(f'Unknown carton panel {face!r}')
    return NORMAL[face]


def tile(mesh, face):
    """Return the usable pixel bounds of a side from the measured shell."""
    v, uv, _ = mesh
    # Each side has a 1200² tile. Select it by the outward-facing axis,
    # not by tile index, which depends on the fitted scan orientation.
    axis = np.asarray(normal(face))
    middle = np.flatnonzero((v @ axis) > .99*(v @ axis).max())
    ids, counts = np.unique((uv[middle]//1200).astype(int), axis=0, return_counts=True)
    key = ids[counts.argmax()]
    points = uv[((uv//1200) == key).all(axis=1)]
    return points.min(axis=0), points.max(axis=0)


def destination(mesh, face, source):
    """Translate a printed sticker in pixel units while keeping its tilt."""
    source = np.array(source, dtype=int)
    if face == '+Y':
        return source
    lo, hi = tile(mesh, face)
    center = lo + (hi-lo)*[.51, .55]
    quad = source + np.rint(center-source.mean(axis=0)).astype(int)
    if np.any(quad < lo+5) or np.any(quad > hi-5):
        raise ValueError(f'Sticker exceeds {face} panel')
    return quad


def _material(tex, i, src, dst):
    # Use the opposite repeat for the complete long panel, including its
    # wear and ink, in all three PBR maps. Secondary waybills on this face
    # move out with it. Preserve factory barcodes and handling symbols.
    base = tex.copy()
    if i == 5:
        # The other side of 05 has an adhesive tag in its top right.
        # This corner is clear on the original +Y copy.
        base[:255,935:1180] = tex[:255,3335:3580]
    if i == 8:
        # A torn waybill also overlaps the printed handling icons on +X.
        base[1246:1415,226:493] = tex[46:215,1426:1693]
    x = 1200*(int(src[0,0])//1200)
    opposite = 2400-x
    base[:1200,x:x+1200] = base[:1200,opposite:opposite+1200]
    # The UV mapping is one-to-one, so no resampling of the barcode.
    mask = np.zeros(tex.shape[:2], dtype=np.uint8)
    cv2.fillConvexPoly(mask, src.astype('i'), 1)
    y, x = np.nonzero(mask)
    dx, dy = dst[0]-src[0]
    base[y+dy,x+dx] = tex[y,x]
    return base


def install(root, i, face, source, destination):
    """Build the face-specific assets atomically. Never mutate a published scan."""
    if face == '+Y':
        return
    # Keep the old geometry and referenced files usable after a later import.
    digest = hashlib.sha256(Path(__file__).read_bytes())
    digest.update(assets.meta(i)['glb_sha256'].encode())
    digest.update(np.asarray([source, destination], dtype='<i4').tobytes())
    parent = assets.SIM/'work/rgbd9/panels'
    folder = parent/f'{i:02d}-{face}-{digest.hexdigest()[:16]}'
    if not folder.exists():
        parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=parent) as tmp:
            staged = Path(tmp)/'textures'
            staged.mkdir()
            for name in assets.MAPS:
                tex = cv2.imread(str(assets.folder(i)/f'{name}.png'))
                out = _material(tex, i, np.asarray(source), np.asarray(destination))
                if not cv2.imwrite(str(staged/f'{name}.png'),out,[cv2.IMWRITE_PNG_COMPRESSION,1]):
                    raise OSError(f'Cannot stage {name} map for carton {i}')
            try:
                staged.rename(folder)
            except OSError:
                if not folder.is_dir():
                    raise
    for name in assets.MAPS:
        path = folder/f'{name}.png'
        if not path.is_file():
            raise FileNotFoundError(path)
        root.find(f"asset/texture[@name='carton_{name}']").set('file', str(path.relative_to(assets.SIM)))

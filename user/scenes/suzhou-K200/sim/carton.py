"""7b9120db66 in metres. Run this file once to convert the supplied GLB.

The free carton uses the centred outer dimensions for contact and inertia.
The visual meshes keep the GLB's measured silhouette, normals and UVs.
Local axes: +X long edge, +Y depth, +Z up. The two labels face -Y.
"""
from pathlib import Path
import json
import math
import struct
import xml.etree.ElementTree as ET

import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "assets" / "carton"
SOURCE = HERE / "assets" / "sources" / "carton" / "7b9120db66_精细建模.glb"
# Extrema across all three primitives in the Y-up GLB.
BOUNDS = np.array([[-.2280387133359909, -.09386860579252243, -.16805598139762878],
                   [ .22463099658489227, .0981990173459053,   .16808538138866425]])
HALF = np.ptp(BOUNDS, axis=0)[[0, 2, 1]] / 2
PARTS = ("shell", "labels", "staples")
MAPS = ("rgb", "orm", "normal")


def _vec(v):
    return " ".join(f"{x:.12g}" for x in v)


def add(asset, worldbody, center, yaw, mass=.65):
    """Add one carton at centre (x, y, z) and yaw (radians). Return its MJCF body."""
    base = "assets/carton/"
    for role in MAPS:
        ET.SubElement(asset, "texture", name="carton_"+role, type="2d", file=base+role+".png")
    paper = ET.SubElement(asset, "material", name="carton_paper", specular=".095", shininess=".19")
    for role in MAPS:
        ET.SubElement(paper, "layer", role=role, texture="carton_"+role)
    ET.SubElement(asset, "material", name="carton_metal", rgba=".69 .65 .57 1",
                  specular=".50", shininess=".55", roughness=".38", metallic=".81")
    b = ET.SubElement(worldbody, "body", name="carton", pos=_vec(center),
                      quat=_vec([math.cos(yaw/2), 0, 0, math.sin(yaw/2)]))
    ET.SubElement(b, "freejoint", name="carton_free")
    for part in PARTS:
        name = "carton_"+part
        ET.SubElement(asset, "mesh", name=name, file=base+part+".msh", inertia="shell")
        material = "carton_metal" if part=="staples" else "carton_paper"
        ET.SubElement(b, "geom", type="mesh", name="carton_visual" if part=="shell" else name,
                      mesh=name, material=material, mass="0", contype="0", conaffinity="0", group="1")
    ET.SubElement(b, "geom", type="box", name="carton_collision", size=_vec(HALF), mass=str(mass),
                  contype="1", conaffinity="14", friction=".20 .003 .0001", solref=".008 1",
                  solimp=".9 .95 .001", rgba="0 0 0 0", group="3")
    return b


def convert(path=SOURCE):
    """Read the uncompressed, identity-node GLB and export native binary MuJoCo meshes."""
    from io import BytesIO
    from PIL import Image
    raw = Path(path).read_bytes()
    magic, version, length, size, chunk = struct.unpack_from("<4sIII4s", raw)
    if (magic, version, length, chunk) != (b"glTF", 2, len(raw), b"JSON"):
        raise ValueError("Expected binary glTF 2.0")
    info = json.loads(raw[20:20+size])
    blob = memoryview(raw)[28+size:]
    if any(set(node)-{"mesh","name"} for node in info["nodes"]):
        raise ValueError("Expected source nodes without additional transforms")

    def view(i):
        v = info["bufferViews"][i]
        p = v.get("byteOffset", 0)
        return blob[p:p+v["byteLength"]]

    def array(i):
        a = info["accessors"][i]
        dtype = {5126: "<f4", 5125: "<u4"}[a["componentType"]]
        return np.frombuffer(view(a["bufferView"]), dtype=dtype).reshape(a["count"], -1)

    def zup(v):
        return (v[:, [0, 2, 1]] * [1, -1, 1]).astype("<f4")

    OUTPUT.mkdir(exist_ok=True, parents=True)
    all_positions = []
    for key, mesh in zip(PARTS, info["meshes"], strict=True):
        prim, = mesh["primitives"]
        fields = prim["attributes"]
        v = array(fields["POSITION"])
        all_positions.append(v)
        n = array(fields["NORMAL"])
        uv = array(fields["TEXCOORD_0"])
        tr = array(prim["indices"]).reshape(-1, 3).astype("<i4")
        if tr.min() < 0 or tr.max() >= len(v):
            raise ValueError("Invalid triangle")
        with (OUTPUT / (key+".msh")).open("wb") as out:
            out.write(struct.pack("<4i", len(v), len(n), len(uv), len(tr)))
            # glTF and binary MSH agree on v=0 at the top of the texture.
            for data in [zup(v-BOUNDS.mean(0)), zup(n), uv, tr]:
                out.write(data.tobytes())
    points = np.vstack(all_positions)
    np.testing.assert_allclose([points.min(0),points.max(0)], BOUNDS, atol=1.e-8)
    for role, image in zip(MAPS, info["images"], strict=True):
        im = Image.open(BytesIO(view(image["bufferView"]))).convert("RGB")
        im.thumbnail((2048,2048), Image.Resampling.LANCZOS)
        im.save(OUTPUT / (role+".png"))
    print("7b9120db66  L × D × H (m)", HALF*2)


if __name__=="__main__":
    convert()

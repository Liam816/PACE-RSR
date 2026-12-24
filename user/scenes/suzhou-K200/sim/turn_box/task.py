"""Sample the right-hand infeed, keeping the four printed sides in carton coordinates."""
from dataclasses import dataclass
import numpy as np

from build import START_Y, Z, sub, vec
from .scene import calibrated_scene, compile_scene, XML
from constraints.turn_box import TurnBox


@dataclass(frozen=True)
class Start:
    x: float
    y: float
    phi: float
    flip: int
    wrist_deg: float

    @property
    def pose(self):
        a = np.deg2rad(self.phi + 180*self.flip)/2
        return np.array([self.x, self.y, Z+.00005, np.cos(a), 0., 0., np.sin(a)])


def sample(seed, rules=TurnBox()):
    rng = np.random.default_rng(seed)
    dx, dy, angle = rng.uniform([-12, -15, -2], [12, 15, 2])
    return Start(1.357+dx/1000, START_Y-.047+dy/1000, -90+angle,
                 int(rng.integers(2)), rng.uniform(*rules.initial_flip_deg))


def prepare(start, path=XML):
    root = calibrated_scene()
    # The scanned carton already has six labels. The synthetic A7 covers its blank end.
    asset = root.find("asset")
    tag = "carton_sort_A7"
    sub(asset, "texture", name=tag, type="2d", file="turn_box/A7.png")
    material = sub(asset, "material", name=tag, specular=.055, shininess=.15,
                   roughness=.86, metallic=0)
    sub(material, "layer", role="rgb", texture=tag)
    sub(asset, "mesh", name=tag, file="turn_box/A7.msh", inertia="shell")
    box = root.find(".//body[@name='carton']")
    sub(box, "geom", name=tag, type="mesh", mesh=tag, material=tag, group=1,
        mass=0, contype=0, conaffinity=0)
    box.set("pos", vec(start.pose[:3]))
    box.set("quat", vec(start.pose[3:]))
    key = root.find("keyframe/key")
    q = np.fromstring(key.get("qpos"), sep=" ")
    q[-7:] = start.pose
    key.set("qpos", vec(q))
    return compile_scene(root, path)

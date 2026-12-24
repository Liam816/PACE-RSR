"""Calibrated K200 workcell. The native URDF TCP stays upstream of the adapter."""
import os
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

import build
from build import D, sub, vec
from capture23.registration import HEIGHT, MODELS, sensor

# Recorder config.home.position_deg, left J1..7 then right J1..7.
HOME = np.deg2rad([10, -40, -20, -70, -80, 0, 10, -10, -40, 20, -70, 80, 0, -10])
CLOCK = {"L": 90, "R": -90}
EXTENSION = .179244 - build.FIT["pad_center_in_TCP_m"][2]
GAP = .600
NEAR = build.FRONT + GAP
OUT = D / 'results' / 'turn_box'
XML = D / ("turn_box.xml" if build.DEFORM else "turn_box_rigid.xml")


def mount(world, side, degrees):
    tcp = world.find(f".//body[@name='TCP_Link_{side}']")
    tool = tcp.find(f"body[@name='suction_{side}']")
    rotation = Rotation.from_euler("z", degrees, degrees=True)
    tool.set("quat", vec(np.roll(rotation.as_quat(), 1)))
    tool.set("pos", vec([0, 0, EXTENSION]))
    # The plate, cups, inertial and contact shapes share one adapter frame.
    for geom in tcp.findall("geom[@group='1']"):
        tcp.remove(geom)
        tool.append(geom)
    sub(tcp, "geom", name="spacer_"+side, type="cylinder",
        size=[.036, (EXTENSION+.004)/2], pos=[0, 0, EXTENSION/2],
        material="k200_silver", group=1, contype=0, conaffinity=0, mass=0)


def calibrated_scene():
    root = build.scene(shoulder=HEIGHT, rig=D/"assets"/"k200_capture")
    world = root.find("worldbody")
    for name, k in MODELS.items():
        cam = world.find(f"camera[@name='{name}']")
        p, r = sensor(name)
        cam.set("pos", vec(p))
        quat = Rotation.from_matrix(r @ np.diag([1, -1, -1])).as_quat()
        cam.set("quat", vec(np.roll(quat, 1)))
        cam.set("focalpixel", vec([k["fx"], k["fy"]]))
    for side, angle in CLOCK.items():
        mount(world, side, angle)
    for name in ("table_transfer", "table_line", "table_surface"):
        item = world.find(f"*[@name='{name}']")
        pos = np.fromstring(item.get("pos"), sep=" ")
        item.set("pos", vec(pos + [GAP-build.CLEARANCE, 0, 0]))
    key = root.find("keyframe/key")
    qpos = np.fromstring(key.get("qpos"), sep=" ")
    qpos[build.AJ] = HOME
    qpos[-7] = 1.357
    world.find("body[@name='carton']").set("pos", vec(qpos[-7:-4]))
    key.set("qpos", vec(qpos))
    key.set("ctrl", vec(HOME))
    return root


def compile_scene(root, path=XML):
    folder = os.path.dirname(os.path.abspath(path))
    if folder != str(D):
        root.find("compiler").set("assetdir", os.path.relpath(D, folder) + "/")
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding="unicode")
    return mj.MjModel.from_xml_path(str(path))


if __name__ == "__main__":
    compile_scene(calibrated_scene())
    print(XML)

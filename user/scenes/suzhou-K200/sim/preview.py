"""Render one synchronized four-camera sample from the free simulation."""
import argparse
import json

import mujoco as mj
import numpy as np
from PIL import Image

from foundation.scene import Scene
from build import D, DT, RESULTS, SCENE
from motion import plan
from optics import Render
from physics import Engine


def preview(seconds):
    model = mj.MjModel.from_xml_path(str(SCENE))
    engine = Engine(model, plan(model))
    engine.advance(round(seconds / DT))
    # A forward solve updates camera and mesh transforms to the integrated pose.
    view = mj.MjData(model)
    view.qpos[:] = engine.data.qpos
    mj.mj_forward(model, view)
    camera = Render(model, samples=2, rays=2, static_cache=False)
    names = ("overview", "top", "head", "front_fisheye")
    frames = [camera.frame(view, name) for name in names]
    rgb = np.vstack([np.hstack(frames[:2]), np.hstack(frames[2:])])
    profile = Scene.load(D.parent).profile()
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"preview-{profile}.png"
    Image.fromarray(rgb).save(path)
    meta = dict(time_s=engine.index * DT, cameras=names, profile=profile, samples=camera.samples,
                rays=camera.rays, sealed_LR=engine.sealed.sum(axis=1).tolist(),
                carton_xyz_m=view.body("carton").xpos.tolist())
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--at", type=float, required=True)
    preview(parser.parse_args().at)

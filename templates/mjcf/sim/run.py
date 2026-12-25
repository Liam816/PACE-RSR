"""A minimal scene using the shared simulation, rendering and profile APIs."""
import argparse
from pathlib import Path

import mujoco as mj
from PIL import Image

from foundation.physics import MuJoCoEngine
from foundation.rendering import Renderer
from foundation.scene import Scene

SIM = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=150)
    args = parser.parse_args()
    scene = Scene.load(SIM.parent)
    model = mj.MjModel.from_xml_path(str(SIM / "model.xml"))
    engine = MuJoCoEngine(model)
    engine.advance(args.steps)
    mj.mj_forward(model, engine.data)
    with Renderer(model, library_dir=SIM / "work", **scene.rendering()) as camera:
        frame = camera.frame(engine.data, "front")
    path = SIM / "results" / f"preview-{scene.profile()}.png"
    path.parent.mkdir(exist_ok=True)
    Image.fromarray(frame).save(path)
    print(f"{engine.data.time:.3f} s · {path}")


if __name__ == "__main__":
    main()

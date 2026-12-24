"""K200 onboard sensor calibration and the projection helpers used by replay."""
import json
from pathlib import Path

from foundation.rendering.lens import AXES, angular_radius, lens, pose, unproject

ROOT = Path(__file__).resolve().parent
MODELS = json.loads((ROOT / 'camera_models.json').read_text())

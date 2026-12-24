"""Input and intermediate paths shared by all capture stages."""
import os
from pathlib import Path

SIM = Path(__file__).resolve().parents[1]
DEFAULT = SIM.parent / "data" / "dec23"
BASE = Path(os.environ.get("K200_DATASET") or DEFAULT).expanduser().resolve()
WORK = SIM / "work" / "capture23"

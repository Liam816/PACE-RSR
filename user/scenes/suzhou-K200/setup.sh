#!/bin/sh
set -eu
cd "$(dirname "$0")"
unset PYTHONPATH PYTHONHOME PYTHONOPTIMIZE VIRTUAL_ENV DYLD_LIBRARY_PATH DYLD_INSERT_LIBRARIES
export PYTHONNOUSERSITE=1 PATH="/usr/bin:/bin:/usr/sbin:/sbin"
echo 'suzhou-K200 · 校验采集输入'
shasum -a 256 -c --quiet config/inputs.sha256
../../../foundation/runtime/setup.sh "$PWD"
echo 'suzhou-K200 · 首次加载 OpenCV、SciPy 和模型可能需要几分钟'
(cd sim && ../.venv/bin/python -c 'import ctypes, mujoco, cv2, scipy, trimesh, sys
from pathlib import Path
from fonts import font
from verify import verify_assets
for name in ("camera", "camera-wrist"):
    ctypes.CDLL(str(Path(f"work/{name}.dylib").resolve()))
for weight in (400,500,600):
    font(30,weight)
font(32,600,True)
print(f"Python {sys.version.split()[0]} · MuJoCo {mujoco.__version__} · 模型校验 {len(verify_assets())} 项通过")')

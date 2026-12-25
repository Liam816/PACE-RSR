#!/bin/sh
set -eu
cd "$(dirname "$0")"
. ../../../foundation/runtime/environment.sh
echo 'suzhou-K200 · 校验采集输入'
psr_check_inputs config/inputs.sha256
set --
if [ "$(uname -s)" = Linux ] && [ -z "${KV_PY:-}" ] && [ "${PSR_SKIP_KVDB_SETUP:-0}" != 1 ]; then
    set -- --extra "$PWD/config/kvdb-linux-x86_64.lock"
fi
../../../foundation/runtime/setup.sh "$PWD" "$@"
echo 'suzhou-K200 · 首次加载 OpenCV、SciPy 和模型可能需要几分钟'
(cd sim && ../.venv/bin/python -c 'import ctypes, mujoco, cv2, scipy, trimesh, sys
from foundation.runtime import native_library
from fonts import font
from verify import verify_assets
for name in ("camera", "camera-wrist"):
    ctypes.CDLL(str(native_library("work", name)))
try:
    for weight in (400,500,600):
        font(30,weight)
    font(32,600,True)
except RuntimeError as error:
    if sys.platform != "linux":
        raise
    print(f"中文标注视频暂不可用。{error}", file=sys.stderr)
print(f"Python {sys.version.split()[0]} · MuJoCo {mujoco.__version__} · 模型校验 {len(verify_assets())} 项通过")')

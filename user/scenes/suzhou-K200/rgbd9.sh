#!/bin/sh
# Full dual-arm trajectories for nine measured cartons, in simulation only.
set -eu
cd "$(dirname "$0")"
unset PYTHONHOME PYTHONPATH PYTHONOPTIMIZE VIRTUAL_ENV DYLD_LIBRARY_PATH DYLD_INSERT_LIBRARIES K200_DATASET
export PATH="/usr/bin:/bin:/usr/sbin:/sbin" PYTHONNOUSERSITE=1 PYTHONHASHSEED=0 PYTHONUNBUFFERED=1 K200_CUP_DEFORMATION=1
./setup.sh
export PATH="$PWD/.runtime/ffmpeg/bin:$PWD/.venv/bin:$PATH"
cd sim
exec python -m rgbd9.pipeline "$@"

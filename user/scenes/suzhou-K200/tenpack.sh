#!/bin/sh
# Full simulator rollout. Never sends commands to a hardware controller.
set -eu
cd "$(dirname "$0")"
unset PYTHONHOME PYTHONPATH PYTHONOPTIMIZE VIRTUAL_ENV DYLD_LIBRARY_PATH DYLD_INSERT_LIBRARIES K200_DATASET
export PATH="/usr/bin:/bin:/usr/sbin:/sbin" PYTHONNOUSERSITE=1 PYTHONHASHSEED=0 PYTHONUNBUFFERED=1 K200_CUP_DEFORMATION=1
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
./setup.sh
export PATH="$PWD/.runtime/ffmpeg/bin:$PWD/.venv/bin:$PATH"
cd sim
exec caffeinate -i python -m tenpack "$@"

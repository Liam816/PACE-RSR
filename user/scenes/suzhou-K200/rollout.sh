#!/bin/sh
# Standalone entry point for new, checked rollouts. v1.0 reference runs stay separate.
set -eu
cd "$(dirname "$0")"
unset PYTHONHOME PYTHONPATH PYTHONOPTIMIZE VIRTUAL_ENV DYLD_LIBRARY_PATH DYLD_INSERT_LIBRARIES K200_DATASET
export PATH="/usr/bin:/bin:/usr/sbin:/sbin" PYTHONNOUSERSITE=1 PYTHONHASHSEED=0 PYTHONUNBUFFERED=1 K200_CUP_DEFORMATION=1
./setup.sh
export PATH="$PWD/.runtime/ffmpeg/bin:$PWD/.venv/bin:$PATH"
cd sim
if [ "${1:-}" = --adaptive ]; then
    shift
    exec python -m turn_box.run "$@"
fi
exec python -m turn_box.collect_varied "$@"

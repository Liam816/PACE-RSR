#!/bin/sh
# One take, one fixed optical calibration and the unmodified v1.0 trajectory.
set -eu
cd "$(dirname "$0")"
unset PYTHONHOME PYTHONPATH PYTHONOPTIMIZE VIRTUAL_ENV DYLD_LIBRARY_PATH DYLD_INSERT_LIBRARIES K200_DATASET
export PATH="/usr/bin:/bin:/usr/sbin:/sbin" PYTHONNOUSERSITE=1 PYTHONHASHSEED=0 PYTHONUNBUFFERED=1 K200_CUP_DEFORMATION=1
if [ -f sim/dec23.xml ] && [ -f sim/results/dec23/capture.npz ] && [ -f sim/results/dec23/head.mp4 ]; then
    ./setup.sh
else
    PSR_PROFILE=reference ./reproduce.sh --mode render --layout six-view --strict
fi
export PATH="$PWD/.runtime/ffmpeg/bin:$PWD/.venv/bin:$PATH"
cd sim
if xcode-select -p >/dev/null 2>&1 && xcrun --find clang++ >/dev/null 2>&1; then
    sh photo/build.sh
else
    mkdir -p work/photo
    shasum -a 256 -c --quiet photo/prebuilt.sha256
    cp ../vendor/runtime/head-macos-arm64.dylib work/photo/head.dylib
fi
python -m photo.render "$@"
if [ "$#" -eq 0 ]; then
    python -m photo.compare
    python -m photo.verify --strict
    echo "已完成  $PWD/results/dec23/photorealism/K200-head-three.mp4"
fi

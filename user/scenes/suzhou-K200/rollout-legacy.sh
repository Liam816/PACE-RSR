#!/bin/sh
set -eu
cd "$(dirname "$0")"
unset PYTHONHOME PYTHONPATH PYTHONOPTIMIZE VIRTUAL_ENV DYLD_LIBRARY_PATH DYLD_INSERT_LIBRARIES K200_DATASET
export PATH="/usr/bin:/bin:/usr/sbin:/sbin" PYTHONNOUSERSITE=1 PYTHONHASHSEED=0 PYTHONUNBUFFERED=1 K200_CUP_DEFORMATION=1
./setup.sh
export PATH="$PWD/.runtime/ffmpeg/bin:$PWD/.venv/bin:$PATH"
cd sim
if [ ! -f dec23.xml ]; then
    python -m capture23.read
    python -m capture23.track
    python -m capture23.model
fi
if xcode-select -p >/dev/null 2>&1 && xcrun --find clang++ >/dev/null 2>&1; then
    sh photo/build.sh
else
    mkdir -p work/photo
    shasum -a 256 -c --quiet photo/prebuilt.sha256
    cp ../vendor/runtime/head-macos-arm64.dylib work/photo/head.dylib
fi
python -m rollout.collect "$@"
python -m rollout.render
python -m rollout.review
python -m rollout.verify
echo "已完成  $PWD/results/rollout/K200-rollout.mp4"

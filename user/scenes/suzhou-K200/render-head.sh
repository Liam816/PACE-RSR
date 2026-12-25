#!/bin/sh
# One take, one fixed optical calibration and the unmodified v1.0 trajectory.
set -eu
cd "$(dirname "$0")"
. ../../../foundation/runtime/environment.sh
unset K200_DATASET
export K200_CUP_DEFORMATION=1
if [ -f sim/dec23.xml ] && [ -f sim/results/dec23/capture.npz ] && [ -f sim/results/dec23/head.mp4 ]; then
    ./setup.sh
else
    PSR_PROFILE=reference ./reproduce.sh --mode render --layout six-view --strict
fi
psr_activate_scene
cd sim
sh photo/build.sh
python -m photo.render "$@"
if [ "$#" -eq 0 ]; then
    python -m photo.compare
    python -m photo.verify --strict
    echo "已完成  $PWD/results/dec23/photorealism/K200-head-three.mp4"
fi

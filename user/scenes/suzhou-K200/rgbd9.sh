#!/bin/sh
# Full dual-arm trajectories for nine measured cartons, in simulation only.
set -eu
cd "$(dirname "$0")"
. ../../../foundation/runtime/environment.sh
unset K200_DATASET
export K200_CUP_DEFORMATION=1
./setup.sh
psr_activate_scene
cd sim
exec python -m rgbd9.pipeline "$@"

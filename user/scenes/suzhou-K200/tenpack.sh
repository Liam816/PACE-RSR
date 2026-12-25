#!/bin/sh
# Full simulator rollout. Never sends commands to a hardware controller.
set -eu
cd "$(dirname "$0")"
. ../../../foundation/runtime/environment.sh
unset K200_DATASET
export K200_CUP_DEFORMATION=1
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
./setup.sh
psr_activate_scene
cd sim
psr_run_awake python -m tenpack "$@"

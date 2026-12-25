#!/bin/sh
# Standalone entry point for new, checked rollouts. v1.0 reference runs stay separate.
set -eu
cd "$(dirname "$0")"
. ../../../foundation/runtime/environment.sh
unset K200_DATASET
export K200_CUP_DEFORMATION=1
./setup.sh
psr_activate_scene
cd sim
if [ "${1:-}" = --adaptive ]; then
    shift
    exec python -m turn_box.run "$@"
fi
exec python -m turn_box.collect_varied "$@"

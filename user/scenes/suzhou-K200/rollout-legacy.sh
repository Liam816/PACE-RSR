#!/bin/sh
set -eu
cd "$(dirname "$0")"
kvdb=
for arg do
    shift
    case "$arg" in
        --kvdb) kvdb=1;;
        --no-kvdb) kvdb=0;;
        --help|-h) echo '用法  ./rollout-legacy.sh [--seed N] [--kvdb | --no-kvdb] [--arm-paths | --no-arm-paths]'; exit 0;;
        *) set -- "$@" "$arg";;
    esac
done
. ../../../foundation/runtime/environment.sh
unset K200_DATASET
export K200_CUP_DEFORMATION=1
./setup.sh
psr_activate_scene
cd sim
if [ -z "$kvdb" ]; then
    kvdb=$(python -c 'from preferences import auto_kvdb; print(int(auto_kvdb()))')
fi
if [ "$kvdb" = 1 ]; then
    KV_PY=$(python -c 'from turn_box.kvdb import label_python; print(label_python())')
    export KV_PY
fi
if [ ! -f dec23.xml ]; then
    python -m capture23.read
    python -m capture23.track
    python -m capture23.model
fi
sh photo/build.sh
python -m rollout.collect "$@"
python -m rollout.render
python -m rollout.review
python -m rollout.verify
if [ "$kvdb" = 1 ]; then
    python -m rollout.kvdb
fi
echo "已完成  $PWD/results/rollout/K200-rollout.mp4"

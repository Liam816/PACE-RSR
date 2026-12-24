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
unset PYTHONHOME PYTHONPATH PYTHONOPTIMIZE VIRTUAL_ENV DYLD_LIBRARY_PATH DYLD_INSERT_LIBRARIES K200_DATASET
export PATH="/usr/bin:/bin:/usr/sbin:/sbin" PYTHONNOUSERSITE=1 PYTHONHASHSEED=0 PYTHONUNBUFFERED=1 K200_CUP_DEFORMATION=1
./setup.sh
export PATH="$PWD/.runtime/ffmpeg/bin:$PWD/.venv/bin:$PATH"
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
if [ "$kvdb" = 1 ]; then
    python -m rollout.kvdb
fi
echo "已完成  $PWD/results/rollout/K200-rollout.mp4"

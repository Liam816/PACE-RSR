#!/bin/sh
# One consecutive block with failures retained. Never overwrite an older block.
set -eu
cd "$(dirname "$0")"
unset PYTHONHOME PYTHONPATH PYTHONOPTIMIZE VIRTUAL_ENV DYLD_LIBRARY_PATH DYLD_INSERT_LIBRARIES K200_DATASET
export PATH="/usr/bin:/bin:/usr/sbin:/sbin" PYTHONNOUSERSITE=1 PYTHONHASHSEED=0 PYTHONUNBUFFERED=1 K200_CUP_DEFORMATION=1
mode=adaptive
case "${1:-}" in
    --fixed) mode=fixed; shift;;
    --adaptive) shift;;
    --paired) mode=paired; shift;;
    *)
        case "${1:-}" in
            [0-9]*) first=$1; shift; set -- --seed "$first" "$@";;
        esac
        format=--film
        for arg do
            case "$arg" in --preview|--film|--verify|--data-only) format=;; esac
        done
        exec ./rollout.sh --count 9 $format "$@";;
esac
usage='用法  ./rollout-nine.sh [--adaptive | --paired | --fixed] [起始种子] [--kvdb | --no-kvdb] [--arm-paths | --no-arm-paths]'
kvdb=
paths=
for arg do
    shift
    case "$arg" in
        --kvdb) kvdb=1;;
        --no-kvdb) kvdb=0;;
        --arm-paths|--no-arm-paths) paths=$arg;;
        --help|-h) echo "$usage"; exit 0;;
        *) set -- "$@" "$arg";;
    esac
done
first=${1:-20261224}
case "$first" in *[!0-9]*) echo "$usage" >&2; exit 2;; esac
if [ "$#" -gt 1 ]; then echo "$usage" >&2; exit 2; fi
./setup.sh
export PATH="$PWD/.runtime/ffmpeg/bin:$PWD/.venv/bin:$PATH"
cd sim
if [ -z "$kvdb" ]; then
    kvdb=$(python -c 'from preferences import auto_kvdb; print(int(auto_kvdb()))')
fi
if xcode-select -p >/dev/null 2>&1 && xcrun --find clang++ >/dev/null 2>&1; then
    sh photo/build.sh
else
    mkdir -p work/photo
    shasum -a 256 -c --quiet photo/prebuilt.sha256
    cp ../vendor/runtime/head-macos-arm64.dylib work/photo/head.dylib
fi
base=results/batch9
out=results/adaptive9
if [ "$mode" = fixed ]; then out=$base; fi
if [ "$first" != 20261224 ] || [ -e "$out" ]; then out="$out-$first-$(date +%Y%m%d-%H%M%S)"; fi
echo "本批结果目录  $PWD/$out"
case "$mode" in
    fixed) python -m turn_box.batch "$out" --first "$first" --fixed ${paths:+"$paths"};;
    adaptive) python -m turn_box.batch "$out" --first "$first" ${paths:+"$paths"};;
    paired)
        if [ "$first" != 20261224 ]; then base="results/batch9-$first-fixed"; fi
        if [ ! -e "$base" ]; then
            python -m turn_box.batch "$base" --first "$first" --fixed ${paths:+"$paths"}
        fi
        python -c 'import json,sys
b=json.load(open(sys.argv[1]))
if b.get("adaptive") or b["seeds"]!=list(range(int(sys.argv[2]),int(sys.argv[2])+9)):
    raise ValueError("基准目录中的策略或种子范围不匹配")' "$base/batch.json" "$first"
        python -m turn_box.batch "$out" --from-batch "$base" ${paths:+"$paths"}
        python -m turn_box.paired "$base" "$out";;
esac
python -m turn_box.batch_replay "$out"
python -m turn_box.batch_report "$out"
python -m turn_box.batch_render "$out"
python -m turn_box.mosaic "$out"
python -m turn_box.batch_check "$out" --package
echo "已完成  $PWD/$out/K200-nine.mp4"
if [ "$kvdb" = 1 ]; then
    python -m turn_box.kvdb_adaptive "$out"
fi

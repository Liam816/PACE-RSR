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
for arg do
    case "$arg" in
        --film|--preview|--kvdb)
            if xcode-select -p >/dev/null 2>&1 && xcrun --find clang++ >/dev/null 2>&1; then
                sh photo/build.sh
            else
                mkdir -p work/photo
                shasum -a 256 -c --quiet photo/prebuilt.sha256
                cp ../vendor/runtime/head-macos-arm64.dylib work/photo/head.dylib
            fi
            break;;
    esac
done
exec python -m turn_box.collect_varied "$@"

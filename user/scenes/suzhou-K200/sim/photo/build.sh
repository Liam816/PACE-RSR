#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
. ../../../../foundation/runtime/environment.sh
if psr_use_prebuilt; then
    mkdir -p work/photo
    # The original ABI is unchanged. The bundled artifact is CPU-only and
    # predates configurable threading. Keep its original release digest.
    shasum -a 256 -c --quiet photo/prebuilt.sha256
    cp ../vendor/runtime/head-macos-arm64.dylib work/photo/head.dylib
else
    ../.venv/bin/python -I ../../../../foundation/runtime/native.py photo/head.cpp work/photo head
fi

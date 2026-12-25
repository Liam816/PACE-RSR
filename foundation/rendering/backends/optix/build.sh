#!/bin/sh
# Usage: CUDA_HOME=/usr/local/cuda OPTIX_ROOT=/path/to/sdk sh build.sh <work> [material-dir]
set -eu
here=$(CDPATH='' cd "$(dirname "$0")" && pwd)
out=${1:?Pass the scene work directory}
materials=${2:-}
cuda=${CUDA_HOME:-/usr/local/cuda}
inc=${OPTIX_INCLUDE_DIR:-${OPTIX_ROOT:-/opt/optix}/include}
test "$(uname -s)" = Linux || { echo 'The OptiX backend requires Linux' >&2; exit 2; }
test -r "$inc/optix.h" || { echo 'Set OPTIX_ROOT to the OptiX SDK or OPTIX_INCLUDE_DIR to its include directory' >&2; exit 2; }
test -x "$cuda/bin/nvcc" || { echo 'Set CUDA_HOME to the CUDA toolkit root' >&2; exit 2; }
mkdir -p "$out"
tmp=$(mktemp -d "$out/.optix.XXXXXX")
trap 'rm -f "$tmp/psr_optix.ptx" "$tmp/psr_optix.so"; rmdir "$tmp"' EXIT
set --
scene=0
if [ -n "$materials" ]; then
    test -f "$materials/psr_materials.cuh" || { echo 'Missing scene psr_materials.cuh' >&2; exit 2; }
    set -- -DPSR_SCENE_MATERIALS=1 -I"$materials"
    scene=1
fi
"$cuda/bin/nvcc" -std=c++17 --ptx -arch=compute_75 -I"$inc" "$@" "$here/programs.cu" -o "$tmp/psr_optix.ptx"
digest=$(sha256sum "$tmp/psr_optix.ptx")
"${CXX:-c++}" -std=c++17 -O3 -fPIC -shared -pthread -DPSR_SCENE_MATERIALS=$scene \
    "-DPSR_PTX_SHA256=\"${digest%% *}\"" \
    -I"$inc" -I"$cuda/include" "$here/driver.cpp" -L"$cuda/lib64/stubs" -lcuda -ldl -o "$tmp/psr_optix.so"
mv "$tmp/psr_optix.ptx" "$out/psr_optix.ptx"
mv "$tmp/psr_optix.so" "$out/psr_optix.so"

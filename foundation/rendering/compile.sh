#!/bin/sh
# Build the shared camera libraries beside a scene's runtime, with relocatable rpaths.
set -eu
source_dir=$(CDPATH='' cd "$(dirname "$0")" && pwd)
out=${1:-work}
mkdir -p "$out"
lib=$("${PYTHON:-python3}" -I -c 'import importlib.util
print(next(iter(importlib.util.find_spec("mitsuba").submodule_search_locations)))')
rel=$("${PYTHON:-python3}" -I -c 'import os,sys; print(os.path.relpath(sys.argv[1], sys.argv[2]))' "$lib" "$out")
case "$(uname -s)" in
  Darwin) opts="-dynamiclib"; ext=dylib; loader='@loader_path' ;;
  *) opts="-fPIC -shared -pthread"; ext=so; loader='$ORIGIN' ;;
esac

# Isolate the wrist shader to keep the other views' fast-math codegen stable.
compile_camera() {
    name="$1"
    shift
    target="$out/$name.$ext"
    "${CXX:-c++}" -std=c++17 -O3 -ffast-math $opts "$@" -I"$lib/include" "$source_dir/camera.cpp" \
        -L"$lib" -lembree3 "-Wl,-rpath,$loader/$rel" -o "$target.$$"
    mv "$target.$$" "$target"
}
compile_camera camera
compile_camera camera-wrist -DPSR_WRIST

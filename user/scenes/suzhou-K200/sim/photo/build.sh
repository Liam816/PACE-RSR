#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
mkdir -p work/photo
lib=$(../.venv/bin/python -I -c 'import importlib.util,os
print(os.path.relpath(next(iter(importlib.util.find_spec("mitsuba").submodule_search_locations))))')
c++ -std=c++17 -O3 -ffast-math -dynamiclib -I"$lib/include" photo/head.cpp -L"$lib" \
   -lembree3 "-Wl,-rpath,@loader_path/../../$lib" -o work/photo/head-new.dylib
mv work/photo/head-new.dylib work/photo/head.dylib

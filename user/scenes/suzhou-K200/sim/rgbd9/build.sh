#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
sh photo/build.sh
mkdir -p work/rgbd9
lib=$(../.venv/bin/python -I -c 'import importlib.util,os
print(os.path.relpath(next(iter(importlib.util.find_spec("mitsuba").submodule_search_locations))))')
c++ -std=c++17 -O3 -ffast-math -dynamiclib -I"$lib/include" rgbd9/sensor.cpp -L"$lib" \
    -lembree3 "-Wl,-rpath,@loader_path/../../$lib" -o work/rgbd9/sensor-new.dylib
mv work/rgbd9/sensor-new.dylib work/rgbd9/sensor.dylib

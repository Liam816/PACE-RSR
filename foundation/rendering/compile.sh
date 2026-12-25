#!/bin/sh
# Isolate the wrist shader so fast-math codegen in the other views stays stable.
set -eu
source_dir=$(CDPATH='' cd "$(dirname "$0")" && pwd)
compile="$source_dir/../runtime/native.py"
out=${1:-work}
# Allow direct builds from a scene's sim/ without activating a shell.
if [ -z "${PYTHON:-}" ] && [ -x ../.venv/bin/python ]; then
    PYTHON=../.venv/bin/python
fi
"${PYTHON:-python3}" -I "$compile" "$source_dir/camera.cpp" "$out" camera
"${PYTHON:-python3}" -I "$compile" "$source_dir/camera.cpp" "$out" camera-wrist --wrist

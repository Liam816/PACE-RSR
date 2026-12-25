#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
sh photo/build.sh
../.venv/bin/python -I ../../../../foundation/runtime/native.py rgbd9/sensor.cpp work/rgbd9 sensor

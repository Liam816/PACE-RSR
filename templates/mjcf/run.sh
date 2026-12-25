#!/bin/sh
set -eu
cd "$(dirname "$0")"
. ../../../foundation/runtime/environment.sh
../../../foundation/runtime/setup.sh "$PWD"
psr_activate_scene
exec .venv/bin/python -I sim/run.py "$@"

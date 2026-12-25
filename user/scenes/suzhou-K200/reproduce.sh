#!/bin/sh
set -eu
cd "$(dirname "$0")"
. ../../../foundation/runtime/environment.sh

./setup.sh
psr_activate_scene
exec .venv/bin/python main.py "$@"

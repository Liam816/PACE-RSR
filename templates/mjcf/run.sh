#!/bin/sh
set -eu
cd "$(dirname "$0")"
../../../foundation/runtime/setup.sh "$PWD"
exec .venv/bin/python -I sim/run.py "$@"

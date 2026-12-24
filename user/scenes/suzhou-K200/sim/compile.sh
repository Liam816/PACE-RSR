#!/bin/sh
set -eu
cd "$(dirname "$0")"
export PYTHON="${PYTHON:-../.venv/bin/python}"
exec sh ../../../../foundation/rendering/compile.sh

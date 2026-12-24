#!/bin/sh
set -eu
cd "$(dirname "$0")"
unset PYTHONPATH PYTHONHOME PYTHONOPTIMIZE VIRTUAL_ENV DYLD_LIBRARY_PATH DYLD_INSERT_LIBRARIES
export PATH="/usr/bin:/bin:/usr/sbin:/sbin" PYTHONNOUSERSITE=1 PYTHONHASHSEED=0 PYTHONUNBUFFERED=1
./setup.sh
export PATH="$PWD/.runtime/ffmpeg/bin:$PWD/.venv/bin:$PATH"
exec .venv/bin/python main.py "$@"

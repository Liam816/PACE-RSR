#!/bin/sh
set -eu
cd "$(dirname "$0")"
./reproduce.sh
open sim/results

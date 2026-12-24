#!/bin/sh
# Development branch only. Rebuild v1.0 inputs when no complete recording exists.
set -eu
cd "$(dirname "$0")"
unset PYTHONHOME PYTHONPATH PYTHONOPTIMIZE K200_DATASET
export K200_CUP_DEFORMATION=1 PYTHONNOUSERSITE=1
xcrun --find clang++ >/dev/null || { echo '试验着色器需要 Apple 命令行开发工具'; exit 2; }
out=sim/results/dec23/head-analysis
src=experiments/photorealism
if [ ! -e sim/results/dec23/capture.npz ] || [ ! -e sim/results/dec23/head.mp4 ] || [ ! -e sim/dec23.xml ] || [ ! -e sim/work/capture23/track.npz ]; then
    PSR_PROFILE=reference ./reproduce.sh --mode render --layout six-view
else
    ./setup.sh
fi
mkdir -p "$out/data"
cp "$src/说明.md" "$src/index.html" "$src/reference/report.png" "$src/reference/overview.png" "$out"
cp "$src"/reference/wrist-*.png "$out/data"
export PYTHONPATH="$PWD/sim"
cd sim
../.venv/bin/python ../experiments/photorealism/probe.py
../.venv/bin/python ../experiments/photorealism/measure.py
echo '诊断页面已生成  sim/results/dec23/head-analysis/index.html'

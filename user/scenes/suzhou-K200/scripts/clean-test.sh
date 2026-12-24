#!/bin/sh
# A fresh, independent checkout for maintainers. Keep all evidence in the new folder.
set -eu
cd "$(dirname "$0")/.."
root=$(mktemp -d "${TMPDIR:-/tmp}/k200-check.XXXXXXXX")
mkdir "$root/home"
echo "验收副本 $root"
git clone --no-hardlinks -q "$(git rev-parse --show-toplevel)" "$root/K200 复现"
cd "$root/K200 复现/user/scenes/suzhou-K200"
git rev-parse HEAD
for file in .venv .runtime sim/work sim/results sim/scene.xml sim/dec23.xml; do
    if [ -e "$file" ]; then echo "副本含有已生成的内容 $file" >&2; exit 1; fi
done
run_clean() {
    env -i HOME="$root/home" PATH=/usr/bin:/bin:/usr/sbin:/sbin LANG=en_US.UTF-8 TMPDIR="$root" "$@"
}
run_clean ./reproduce.sh
run_clean .venv/bin/python -I scripts/audit.py
run_clean ./reproduce.sh --mode simulate --cup-deformation off
run_clean K200_CUP_DEFORMATION=0 .venv/bin/python -I scripts/audit.py
run_clean ./reproduce.sh --mode replay --cup-deformation off
git diff --exit-code
test -z "$(git status --porcelain)"
echo "干净复现完成 $root/K200 复现/user/scenes/suzhou-K200/sim/results"

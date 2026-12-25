#!/bin/sh
# Install the shared, pinned toolchain into an isolated scene directory.
set -eu
bundle=$(cd "$(dirname "$0")" && pwd -P)
repo=$(cd "$bundle/../.." && pwd -P)
. "$bundle/environment.sh"
cd "${1:?Pass a scene directory}"
shift
test -d sim || { echo 'Missing sim/ in scene directory' >&2; exit 2; }
if [ "$(uname -s)" = Linux ]; then
    echo 'PSR · Linux x86_64'
    "${PSR_PYTHON:-python3}" -I "$bundle/linux.py" --scene "$PWD" "$@"
    python="$PWD/.venv/bin/python"
    (cd sim && PYTHON="$python" sh "$repo/foundation/rendering/compile.sh")
    exit 0
fi
if [ "$(uname -s)-$(uname -m)" != Darwin-arm64 ] || [ "$(sw_vers -productVersion | cut -d. -f1)" -lt 26 ]; then
    echo '当前离线包需要 Apple Silicon 和 macOS 26 或更新版本。' >&2
    exit 2
fi
echo 'PSR · 校验离线依赖'
(cd "$bundle" && shasum -a 256 -c --quiet inputs.sha256)
mkdir -p .runtime sim/work
hash=$(shasum -a 256 "$bundle/inputs.sha256" | cut -d' ' -f1)
if [ ! -x .runtime/python/bin/python3 ] || [ ! -x .runtime/ffmpeg/bin/ffmpeg ] || [ "$(cat .runtime/installed 2>/dev/null || :)" != "$hash" ]; then
    for archive in "$bundle"/vendor/runtime/*.tar.gz; do tar -xzf "$archive" -C .runtime; done
    echo "$hash" > .runtime/installed
fi
export PATH="$PWD/.runtime/ffmpeg/bin:$PATH"
ffmpeg -hide_banner -encoders 2>/dev/null | grep ' libx264 ' >/dev/null || { echo '无法加载 H.264 编码器。' >&2; exit 2; }
ffprobe -version >/dev/null
stamp=$(printf '%s\n%s\n%s' "$PWD" "$repo" "$hash" | shasum -a 256 | cut -d' ' -f1)
if [ ! -x .venv/bin/python ] || [ "$(cat .venv/psr.lock 2>/dev/null || :)" != "$stamp" ]; then
    echo 'PSR · 创建场景专用 Python 环境并离线安装依赖'
    if [ -e .venv ]; then
        backup=$(mktemp -d .runtime/old-venv.XXXXXXXX)
        mv .venv "$backup/env"
    fi
    .runtime/python/bin/python3 -I -m venv --symlinks .venv
    .venv/bin/python -I -m pip --isolated install --no-index --no-cache-dir --disable-pip-version-check \
        --find-links "$bundle/vendor/wheels/macos-arm64" --only-binary=:all: --require-hashes -r "$bundle/requirements-macos-arm64.lock"
    # Also expose foundation to isolated interpreters, spawned workers and old entry points.
    site=$(.venv/bin/python -I -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
    printf '%s\n' "$repo" > "$site/pace_rsr.pth"
    echo "$stamp" > .venv/psr.lock
fi
.venv/bin/python -I -m pip --isolated --no-cache-dir check

if psr_use_prebuilt; then
    echo 'PSR · 加载随附的 arm64 渲染器'
    for name in camera camera-wrist; do
        cp "$bundle/vendor/runtime/$name-macos-arm64.dylib" "sim/work/$name.dylib"
    done
else
    echo 'PSR · 从源码编译 CPU 渲染器'
    python="$PWD/.venv/bin/python"
    (cd sim && PYTHON="$python" sh "$repo/foundation/rendering/compile.sh")
fi

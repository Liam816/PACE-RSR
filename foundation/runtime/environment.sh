# Shared setup and task paths. Preserve PSR_*, CUDA and scheduler settings.
unset CDPATH PYTHONPATH PYTHONHOME PYTHONOPTIMIZE VIRTUAL_ENV DYLD_LIBRARY_PATH DYLD_INSERT_LIBRARIES
export PYTHONNOUSERSITE=1 PYTHONHASHSEED=0 PYTHONUNBUFFERED=1
case "$(uname -s)" in
    Darwin) PATH="/usr/bin:/bin:/usr/sbin:/sbin" ;;
    Linux) PATH="/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin:${PATH:-}" ;;
    *) echo "Unsupported PSR host: $(uname -s)" >&2; exit 2 ;;
esac
export PATH

psr_activate_scene() {
    export PATH="$PWD/.venv/bin:${PSR_FFMPEG_DIR:-$PWD/.runtime/ffmpeg/bin}:$PATH"
}

psr_check_inputs() {
    if command -v sha256sum >/dev/null; then
        sha256sum --check --quiet "$1"
    else
        shasum -a 256 -c --quiet "$1"
    fi
}

psr_run_awake() {
    if [ "$(uname -s)" = Darwin ]; then
        exec caffeinate -i "$@"
    fi
    exec "$@"
}

# The shipped arm64 camera and pass share the original Embree 3 scene ABI.
# They cannot honor a custom library, compiler or thread budget.
psr_use_prebuilt() {
    if [ "$(uname -s)" != Darwin ] || [ -n "${CXX:-}" ] || xcrun --find clang++ >/dev/null 2>&1; then
        return 1
    fi
    if [ "$(uname -m)" != arm64 ] || [ "${PSR_RENDER_THREADS:-8}" != 8 ] || [ -n "${PSR_EMBREE_ROOT:-}" ]; then
        echo 'Only the default Apple Silicon CPU runtime can use the prebuilt renderer. Install Xcode Command Line Tools.' >&2
        exit 2
    fi
    return 0
}

#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
export LC_ALL=C
{
    printf '%s\n' requirements.txt requirements-macos-arm64.lock
    find vendor -type f ! -name '.*'
} | sort | while IFS= read -r file; do shasum -a 256 "$file"; done > inputs.sha256

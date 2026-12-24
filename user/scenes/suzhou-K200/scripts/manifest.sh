#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
export LC_ALL=C
{
    printf '%s\n' sim/assets/checksums.json sim/camera_models.json sim/capture23/extrinsics.json sim/vendor/viewer.bundle.js sim/capture23/reference.json config/reference.json
    find data sim/measurement -type f ! -name '.*'
} | sort | while IFS= read -r file; do shasum -a 256 "$file"; done > config/inputs.sha256

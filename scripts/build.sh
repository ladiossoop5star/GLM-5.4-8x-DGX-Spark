#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
[[ $(uname -m) == aarch64 ]] || { echo 'ARM64 build host required' >&2; exit 1; }
mkdir -p .build
exec 9>.build/lock
flock -n 9
base=$(python3 -c 'import json; print(json.load(open("config/sources.lock.json"))["image"])')
python3 scripts/assemble.py
tag=${BUILD_TAG:-glm54-eight:fp8}
docker build --network=none --pull=false --build-arg BASE="$base" -t "$tag" .build/context
python3 scripts/verify_image.py "$tag"

#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1
bash -n glm54
bash -n scripts/build.sh
python3 -m unittest discover -s tests -v
./glm54 plan --inventory config/cluster.example.json | awk 'END {exit NR != 8}'
python3 bench/stream.py --help >/dev/null
python3 bench/smoke.py --help >/dev/null
python3 docs/figures.py --check

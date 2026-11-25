#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${ABLATION_PYTHON:-.venv/bin/python}"
mkdir -p data/results/geometria_20261103/logs
for stage in verify oracle run analyze; do
    "$PYTHON" -u tests/run_geometry_ablation.py "$stage" 2>&1 | tee -a "data/results/geometria_20261103/logs/$stage.log"
done

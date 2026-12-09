#!/usr/bin/env bash
# Reproduce every Milestone 1 result: splits, features, tables, figures and the report PDF.
# Usage: ./run_m1.sh            (expects the dataset in data/; run src/m1_00_download.py first)
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-.venv/bin/python}"
export PYTHONPATH=src

start=$(date +%s)
for step in \
    m1_01_splits m1_02_preprocessing m1_03_handcrafted m1_04_backbone m1_05_bovw \
    m1_06_feature_matrices m1_07_knn_grid m1_08_mrmr m1_09_evaluate_test m1_10_split_check \
    m1_11_cost m1_12_figures; do
    echo "=== ${step}"
    "$PY" "src/${step}.py"
done
end=$(date +%s)
printf '{"seconds": %d, "steps": "m1_01 .. m1_12"}\n' "$((end - start))" > results/logs/pipeline_time.json
echo "pipeline: $((end - start)) s"

echo "=== m1_13_report"
"$PY" src/m1_13_report.py

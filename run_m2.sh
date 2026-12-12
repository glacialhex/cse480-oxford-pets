#!/usr/bin/env bash
# Reproduce every Milestone 2 result: classifier search, segmentation, the TEST evaluations, figures and the report.
# Usage: ./run_m2.sh   (expects the dataset in data/ and the Milestone 1 splits/ and features/; a CUDA GPU is
# strongly recommended: the results in the report took about 4 hours on an RTX 3060 12 GB)
# Every training step skips trials whose record already exists in results/logs/, so the script can be restarted.
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-.venv/bin/python}"
export PYTHONPATH=src

for step in \
    m2_00_checks m2_01_classifiers m2_02_tuning m2_04_semantic m2_05_instance \
    m2_03_evaluate_test m2_06_segmentation_test \
    m2_07_error_analysis m2_08_box_noise m2_12_figures m2_13_report; do
    echo "=== ${step}"
    "$PY" "src/${step}.py"
done

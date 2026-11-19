#!/usr/bin/env bash
# Sequential CPU queue: E1, E2 inputs, E2, E3 inputs, E3.
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
for step in s2_encoding_svm s3_control_features s4_nested_selection s5_kinematic_transfer s6_competitive; do
  echo "=== $step start $(date '+%F %T')"
  .venv/Scripts/python scripts/$step.py > runs/$step.log 2>&1 || { echo "=== $step FAILED $(date '+%F %T')"; tail -20 runs/$step.log; exit 1; }
  echo "=== $step done $(date '+%F %T')"
done

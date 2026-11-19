#!/usr/bin/env bash
# Addendum A queue: wait for rendering, then GPU features, fusion evaluation, analysis.
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
until [ -f runs/variants/manifest.json ]; do sleep 20; done
for step in x2_variant_transfer x3_fusion_eval x4_analyze; do
  echo "=== $step start $(date '+%F %T')"
  .venv/Scripts/python scripts/$step.py > runs/$step.log 2>&1 || { echo "=== $step FAILED $(date '+%F %T')"; tail -20 runs/$step.log; exit 1; }
  echo "=== $step done $(date '+%F %T')"
done

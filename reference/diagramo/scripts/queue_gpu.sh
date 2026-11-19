#!/usr/bin/env bash
# Sequential GPU queue: E4 networks.
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
for job in "small speed_altitude_azimuth" "small static" "resnet18 speed_altitude_azimuth" "resnet18 static"; do
  set -- $job
  echo "=== $1 $2 start $(date '+%F %T')"
  .venv/Scripts/python scripts/s7_cnn.py $1 $2 > runs/s7_$1_$2.log 2>&1 || { echo "=== $1 $2 FAILED $(date '+%F %T')"; tail -20 runs/s7_$1_$2.log; exit 1; }
  echo "=== $1 $2 done $(date '+%F %T')"
done

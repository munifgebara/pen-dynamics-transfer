#!/usr/bin/env bash
# Addendum C queue: cheap improvement candidates first, then the remaining encoder screening.
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
PY=.venv/Scripts/python
SPA=minimap_V3__resnet18__speed_pressure_altitude
AIR=minimap_V3air__resnet18__air_order_pressure
step() { echo "=== $1 start $(date '+%T')"; shift; "$@" 2>&1 | grep -v "ERRO\|Raz" >> runs/queue_paper_detail.log || { echo "=== FAILED $(date '+%T')"; exit 1; }; echo "=== done $(date '+%T')"; }
step candidates $PY scripts/r2_paper_eval.py kinematic --seeds 0 1 2 --sets $AIR "$SPA+$AIR" "kinematic74+$SPA" "kinematic74+$AIR" "kinematic74+$SPA+$AIR"
step stack_kinematic $PY scripts/r6_stacking.py kinematic74
step stack_spa $PY scripts/r6_stacking.py $SPA
step stack_spa_air $PY scripts/r6_stacking.py $SPA $AIR
step stack_spa_air_kin $PY scripts/r6_stacking.py $SPA $AIR --with-kinematic
step vit $PY scripts/r2_paper_eval.py minimaps --seeds 0 1 2 --sets $(for e in static speed pressure altitude azimuth speed_pressure_altitude speed_pressure_azimuth speed_altitude_azimuth pressure_altitude_azimuth; do echo minimap_V3__vit_b_16__$e; done) minimap_V3air__vit_b_16__air_order_pressure
step resnet50 $PY scripts/r2_paper_eval.py minimaps --seeds 0 1 2 --sets $(for e in static speed pressure altitude azimuth speed_pressure_altitude speed_pressure_azimuth speed_altitude_azimuth pressure_altitude_azimuth; do echo minimap_V3__resnet50__$e; done) minimap_V3air__resnet50__air_order_pressure
step effnet $PY scripts/r2_paper_eval.py minimaps --seeds 0 1 2 --sets $(for e in static speed pressure altitude azimuth speed_pressure_altitude speed_pressure_azimuth speed_altitude_azimuth pressure_altitude_azimuth; do echo minimap_V3__efficientnet_b4__$e; done) minimap_V3air__efficientnet_b4__air_order_pressure

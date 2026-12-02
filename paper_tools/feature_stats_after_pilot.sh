#!/usr/bin/env bash
# Author, 2 Dec 2026 ~00:40: run the feature-statistics diagnostic (inference only, a few minutes, ~1 GB GPU) once both muZone-F
# pilot runs have their checkpoints. Waits for GPU < 75 C and CPU < 75 C first.
set -u
TOOLS="$(cd "$(dirname "$0")" && pwd)"; cd "$TOOLS/../mmdetection_github"; PRE="$TOOLS/runs_preeval"
until [ -f "$PRE/muzone_f_frz_16bit_f0_s0_e12d/DONE" ] && [ -f "$PRE/direct_f_frz_16bit_f0_s0_e12d/DONE" ]; do sleep 30; done
until [ "$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader)" -lt 75 ] && \
      [ "$(sensors | awk '/Package id 0/{gsub(/[+°C]/,"",$4); print int($4); exit}')" -lt 75 ]; do sleep 10; done
echo "$(date '+%F %T') feature_stats start" >> "$TOOLS/runs_main/main.log"
nice -n 10 ~/miniconda3/envs/openmmlab/bin/python ../paper_tools/feature_stats.py --n 200
echo "$(date '+%F %T') feature_stats finished, exit $?" >> "$TOOLS/runs_main/main.log"

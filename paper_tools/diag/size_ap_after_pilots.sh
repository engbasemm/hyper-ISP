#!/usr/bin/env bash
# Author, 2 Dec 2026 ~10:20: run diag/size_ap.py (inference only, ~1 GB GPU, a few minutes) once the 4 amendment-10 recipe pilots
# are DONE. Waits for GPU < 75 C and CPU < 75 C first.
set -u
TOOLS="$(cd "$(dirname "$0")/.." && pwd)"; cd "$TOOLS/../mmdetection_github"; PRE="$TOOLS/runs_preeval"
for r in raw_adapter_frz_16bit_rb_f0_s0_e7 muzone_d_frz_16bit_rb_f0_s0_e7 raw_adapter_frz_16bit_rc_f0_s0_e12d muzone_d_frz_16bit_rc_f0_s0_e12d; do
  until [ -f "$PRE/$r/DONE" ]; do sleep 30; done; done
until [ "$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader)" -lt 75 ] && \
      [ "$(sensors | awk '/Package id 0/{gsub(/[+°C]/,"",$4); print int($4); exit}')" -lt 75 ]; do sleep 10; done
echo "$(date '+%F %T') size_ap diagnostic start (author request)" >> "$TOOLS/runs_main/main.log"
OMP_NUM_THREADS=4 nice -n 10 ~/miniconda3/envs/openmmlab/bin/python ../paper_tools/diag/size_ap.py > "$TOOLS/diag/size_ap.log" 2>&1
echo "$(date '+%F %T') size_ap diagnostic finished, exit $?" >> "$TOOLS/runs_main/main.log"

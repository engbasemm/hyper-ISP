#!/usr/bin/env bash
# Frozen-backbone validation pilot ahead of job 6 (author, 1 Dec 2026 ~15:50; PREDECLARED.md amendment 6). Waits until lane A's
# current run has its DONE file, stops the old lane A launcher (process group 2640607) between runs, trains on the validation split
# (fold0, never the test set) muZone-S and full muZone with the frozen backbone, seed 0, then restarts lane A (job 6 next).
set -u
TOOLS="$(cd "$(dirname "$0")" && pwd)"; cd "$TOOLS/../mmdetection_github"
PY=~/miniconda3/envs/openmmlab/bin/python; RUNS="$TOOLS/runs_main"; INIT="$TOOLS/runs_tune/chosen_init.json"
CUR=muzone_s_16bit_n4mu3.63_test_s2_e12d; OLD=2640607
log() { echo "$(date '+%F %T') [pilot] $*" | tee -a "$RUNS/main.log"; }
log "waiting for $CUR to finish, then lane A pauses for the frozen validation pilot"
until [ -f "$RUNS/$CUR/DONE" ]; do sleep 1; done
kill -TERM -- -$OLD 2>/dev/null; sleep 10; kill -KILL -- -$OLD 2>/dev/null
log "old lane A launcher stopped (pgid $OLD); claims it held are released by release_stale"
setsid nohup bash "$TOOLS/temps_log.sh" $$ > /dev/null 2>&1 &
PREEVAL_WORKERS=4 nice -n 10 $PY ../paper_tools/preeval.py --split fold0 --epochs 12 --lr-decay --init-json "$INIT" --frozen \
    --seeds 0 --runs muzone_s:16 muzone:16
log "pilot finished; lane A restarts (job 6 next)"
cd "$TOOLS/.."; exec bash paper_tools/run_queue.sh A

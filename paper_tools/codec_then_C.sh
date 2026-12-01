#!/usr/bin/env bash
# Codec ahead of job 6 seeds 1-2 (author, 1 Dec 2026 ~16:40). Waits until job 6 seed 0 has its DONE file, stops the old lane C
# launcher (process group 2569730) between runs, trains the learned codec (seeds 0-2, test split, 4 workers, batch 8 as declared),
# then restarts lane C. Lane A takes job 6 seeds 1-2 after the pilot. Two runs on the GPU at a time, as before.
set -u
TOOLS="$(cd "$(dirname "$0")" && pwd)"; cd "$TOOLS/../mmdetection_github"
PY=~/miniconda3/envs/openmmlab/bin/python; RUNS="$TOOLS/runs_main"; INIT="$TOOLS/runs_tune/chosen_init.json"
CUR=raw_adapter_own_8bit_test_s0_e7; OLD=2569730
log() { echo "$(date '+%F %T') [codec-C] $*" | tee -a "$RUNS/main.log"; }
log "waiting for $CUR to finish, then lane C runs the codec"
until [ -f "$RUNS/$CUR/DONE" ]; do sleep 1; done
kill -TERM -- -$OLD 2>/dev/null; sleep 10; kill -KILL -- -$OLD 2>/dev/null
log "old lane C launcher stopped (pgid $OLD)"
for c in "$RUNS"/*/CLAIMED; do d=$(dirname "$c"); [ -f "$d/DONE" ] && continue; pid=$(cat "$c"); kill -0 "$pid" 2>/dev/null && continue
  pgrep -f -- "$(basename "$d")/config.py" > /dev/null && continue; rm -f "$c"; log "released stale claim: $(basename "$d")"; done
export PROTOCOL_PARALLEL_TEST=1
PREEVAL_WORKERS=4 nice -n 10 $PY ../paper_tools/preeval.py --split test --epochs 12 --lr-decay --init-json "$INIT" --seeds 0 1 2 \
    --runs muzone_s:16:c4L
log "codec finished; lane C restarts"
cd "$TOOLS/.."; exec bash paper_tools/run_queue.sh C

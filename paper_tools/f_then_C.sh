#!/usr/bin/env bash
# Author, 1 Dec 2026 ~18:40: if the pilot passes (amendment 6), family F gets lane C too. Waits for codec seed 0's DONE; on PASS stops
# the codec launcher (pgid 681064) between runs, trains family F (claims share the seeds with lane A), then codec seeds 1-2, then
# lane C's queue. On FAIL or PENDING it does nothing and the codec continues.
set -u
TOOLS="$(cd "$(dirname "$0")" && pwd)"; cd "$TOOLS/../mmdetection_github"
PY=~/miniconda3/envs/openmmlab/bin/python; RUNS="$TOOLS/runs_main"; INIT="$TOOLS/runs_tune/chosen_init.json"
CUR=muzone_s_16bit_c4L_test_s0_e12d; OLD=681064
log() { echo "$(date '+%F %T') [F-C] $*" | tee -a "$RUNS/main.log"; }
until [ -f "$RUNS/$CUR/DONE" ]; do sleep 1; done
if ! r=$($PY "$TOOLS/pilot_rule.py"); then log "pilot rule: $r -> lane C keeps the codec"; exit 0; fi
kill -TERM -- -$OLD 2>/dev/null; sleep 10; kill -KILL -- -$OLD 2>/dev/null
log "pilot rule: $r -> codec launcher stopped after seed 0; lane C trains family F"
for c in "$RUNS"/*/CLAIMED; do d=$(dirname "$c"); [ -f "$d/DONE" ] && continue; pid=$(cat "$c"); kill -0 "$pid" 2>/dev/null && continue
  pgrep -f -- "$(basename "$d")/config.py" > /dev/null && continue; rm -f "$c"; log "released stale claim: $(basename "$d")"; done
export PROTOCOL_PARALLEL_TEST=1
PREEVAL_WORKERS=4 nice -n 10 $PY ../paper_tools/preeval.py --split test --epochs 12 --lr-decay --init-json "$INIT" --frozen --seeds 0 1 2 --runs muzone:16
PREEVAL_WORKERS=4 nice -n 10 $PY ../paper_tools/preeval.py --split test --epochs 12 --lr-decay --init-json "$INIT" --seeds 0 1 2 --runs muzone_s:16:c4L
log "family F and codec done; lane C restarts"
cd "$TOOLS/.."; exec bash paper_tools/run_queue.sh C

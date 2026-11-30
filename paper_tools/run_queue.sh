#!/usr/bin/env bash
# Detached run queue: everything still to train, one job at a time through protocol.py (lock, thermal guard), independent of any
# Claude session. Start:  setsid nohup bash paper_tools/run_queue.sh [PID_TO_WAIT_FOR [LAUNCHER_PIDS_TO_STOP...]] > runs_main/queue.log 2>&1 &
# Finished runs are skipped (DONE). A run claimed by a launcher that no longer exists is released and trained again.
set -u
TOOLS="$(cd "$(dirname "$0")" && pwd)"; cd "$TOOLS/../mmdetection_github"
PY=~/miniconda3/envs/openmmlab/bin/python
RUNS="$TOOLS/runs_main"; INIT="$TOOLS/runs_tune/chosen_init.json"
log() { echo "$(date '+%F %T') [queue] $*" | tee -a "$RUNS/main.log"; }

# 1. hand-over: wait for a training process still owned by an old launcher, then stop that launcher between runs
WAIT_PID="${1:-}"; shift || true
if [ -n "$WAIT_PID" ]; then
  log "waiting for training process $WAIT_PID (old launcher) to finish"
  while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 1; done
  for p in "$@"; do                                           # old launchers: stop them and any training they just started
    for c in $(pgrep -P "$p"); do pkill -TERM -g "$(ps -o pgid= -p "$c" | tr -d ' ')" 2>/dev/null; done
    kill -TERM "$p" 2>/dev/null
  done
  sleep 5; log "old launchers stopped: $*"
fi

release_stale() {                                             # CLAIMED without DONE, launcher gone, no process training it
  for c in "$RUNS"/*/CLAIMED; do
    d=$(dirname "$c"); [ -f "$d/DONE" ] && continue
    pid=$(cat "$c" 2>/dev/null); kill -0 "$pid" 2>/dev/null && continue
    pgrep -f -- "$(basename "$d")/config.py" > /dev/null && continue
    rm -f "$c"; log "released stale claim: $(basename "$d") (launcher $pid gone)"
  done
}
run() { release_stale; nice -n 10 $PY ../paper_tools/preeval.py --split test --epochs 12 --lr-decay --init-json "$INIT" "$@"; }

R4="direct:16:n4mu0 direct:16:n4mu255 direct:16:n4mu37 direct:16:n4mu3.63 muzone_s:16:n4mu3.63 raw_adapter:16:n4mu0"
R6="${R4//n4mu/n6mu}"
EXT4="muzone_s:16:q4 muzone_s:16:q4:rho3.611 direct:16:n4log direct:16:n4gamma direct:16:n4knee"
EXT6="muzone_s:16:q6 muzone_s:16:q6:rho3.611 direct:16:n6log direct:16:n6gamma direct:16:n6knee"
# 6-bit gate (author, 1 Dec 2026; rule in PREDECLARED.md): the 6-bit rows run only when $RUNS/GO_6BIT exists. It is created once
# the 4-bit rows have 3 seeds and the rule is met; NO_6BIT records the opposite decision. No file yet: skipped now, checked again in pass 2.
six_bit() {
  if [ -f "$RUNS/GO_6BIT" ]; then run --seeds 0 1 2 --runs $R6; run --seeds 0 1 2 --runs $EXT6
  elif [ -f "$RUNS/NO_6BIT" ]; then log "6-bit rows not run (NO_6BIT)"
  else log "6-bit rows skipped for now: no GO_6BIT / NO_6BIT decision yet"; fi
}
for pass in 1 2; do
  log "pass $pass: seeds 3-4, 4-bit rate study, frozen backbone, PASCAL RAW, 4-bit extension, 6-bit rows (gated)"
  run --seeds 3 4 --runs raw_adapter:16 muzone:16
  run --seeds 0 1 2 --runs $R4
  run --frozen --seeds 0 1 2 --runs direct:16 raw_adapter:16 muzone_s:16 muzone:16      # family D (PREDECLARED.md)
  for ds in pascal_low pascal_normal pascal_oe; do run --dataset $ds --seeds 0 1 2 --runs direct:8 raw_adapter:8 muzone_s:8; done
  run --seeds 0 1 2 --runs $EXT4
  six_bit
done
log "queue finished"

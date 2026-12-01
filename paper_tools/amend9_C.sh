#!/usr/bin/env bash
# Author, 2 Dec 2026 ~01:10 (amendment 9): when the muZone-D pilot is DONE, restart lane C (pgid 2233675, amendment-8 code) between
# runs with the current run_queue.sh (H if D passed; D2 pilot if D failed). A run it may have just started is stopped and released.
set -u
TOOLS="$(cd "$(dirname "$0")" && pwd)"; RUNS="$TOOLS/runs_main"
log() { echo "$(date '+%F %T') [amend9-C] $*" | tee -a "$RUNS/main.log"; }
log "waiting for muzone_d_frz_16bit_f0_s0_e12d, then lane C restarts with amendment 9"
until [ -f "$TOOLS/runs_preeval/muzone_d_frz_16bit_f0_s0_e12d/DONE" ]; do sleep 1; done
kill -TERM -- -2233675 2>/dev/null; sleep 3; kill -KILL -- -2233675 2>/dev/null
for c in "$RUNS"/*/CLAIMED "$TOOLS"/runs_preeval/*/CLAIMED; do
  d=$(dirname "$c"); [ -f "$d/DONE" ] && continue; pid=$(cat "$c" 2>/dev/null); kill -0 "$pid" 2>/dev/null && continue
  for p in $(pgrep -f -- "$(basename "$d")/config.py"); do g=$(ps -o pgid= -p "$p" | tr -d ' '); [ -n "$g" ] && kill -TERM -- -"$g" 2>/dev/null; done
  sleep 8; for p in $(pgrep -f -- "$(basename "$d")/config.py"); do kill -KILL "$p" 2>/dev/null; done
  rm -f "$c"; log "released claim $(basename "$d")"
done
log "lane C restarts"
cd "$TOOLS/.."; exec bash paper_tools/run_queue.sh C

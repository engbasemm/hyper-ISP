#!/usr/bin/env bash
# Author, 2 Dec 2026 ~00:55 (amendment 8): when runs_preeval/direct_f_frz_16bit_f0_s0_e12d is DONE, stop lane C's launcher (pgid 1380835) between runs, stop a
# run it may have just started (claim of a dead launcher, no DONE), release that claim, restart lane C with the current run_queue.sh.
set -u
TOOLS="$(cd "$(dirname "$0")" && pwd)"; RUNS="$TOOLS/runs_main"
log() { echo "$(date '+%F %T') [amend8-C] $*" | tee -a "$RUNS/main.log"; }
log "waiting for direct_f_frz_16bit_f0_s0_e12d, then lane C switches to amendment 8"
until [ -f "$TOOLS/runs_preeval/direct_f_frz_16bit_f0_s0_e12d/DONE" ]; do sleep 1; done
kill -TERM -- -1380835 2>/dev/null; sleep 3; kill -KILL -- -1380835 2>/dev/null
for c in "$RUNS"/*/CLAIMED "$TOOLS"/runs_preeval/*/CLAIMED; do
  d=$(dirname "$c"); [ -f "$d/DONE" ] && continue; pid=$(cat "$c" 2>/dev/null); kill -0 "$pid" 2>/dev/null && continue
  if pgrep -f -- "$(basename "$d")/config.py" > /dev/null; then pkill -TERM -f -- "$(basename "$d")/config.py"; sleep 8
    pkill -KILL -f -- "$(basename "$d")/config.py"; log "stopped a run lane C had just started: $(basename "$d")"; fi
  rm -f "$c"; log "released claim $(basename "$d")"
done
log "lane C restarts"
cd "$TOOLS/.."; exec bash paper_tools/run_queue.sh C

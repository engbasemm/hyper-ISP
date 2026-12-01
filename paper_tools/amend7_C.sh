#!/usr/bin/env bash
# Author, 1 Dec 2026 ~21:45 (amendment 7): when muzone_frz_16bit_test_s1_e12d is DONE, stop launcher pgid 945306 between runs (and a run it may have just
# started, muzone_s_16bit_c4L_test_s1_e12d), release its claims, and restart lane C with the current run_queue.sh (muZone-F pilot, family G, family K first).
set -u
TOOLS="$(cd "$(dirname "$0")" && pwd)"; RUNS="$TOOLS/runs_main"
log() { echo "$(date '+%F %T') [amend7-C] $*" | tee -a "$RUNS/main.log"; }
log "waiting for muzone_frz_16bit_test_s1_e12d, then lane C switches to amendment 7"
until [ -f "$RUNS/muzone_frz_16bit_test_s1_e12d/DONE" ]; do sleep 1; done
kill -TERM -- -945306 2>/dev/null; pkill -TERM -f -- "muzone_s_16bit_c4L_test_s1_e12d/config.py" 2>/dev/null; sleep 10
kill -KILL -- -945306 2>/dev/null; pkill -KILL -f -- "muzone_s_16bit_c4L_test_s1_e12d/config.py" 2>/dev/null; sleep 2
if [ -f "$RUNS/muzone_s_16bit_c4L_test_s1_e12d/CLAIMED" ] && [ ! -f "$RUNS/muzone_s_16bit_c4L_test_s1_e12d/DONE" ]; then rm -f "$RUNS/muzone_s_16bit_c4L_test_s1_e12d/CLAIMED"; log "released muzone_s_16bit_c4L_test_s1_e12d"; fi
log "old launcher (pgid 945306) stopped; lane C restarts"
cd "$TOOLS/.."; exec bash paper_tools/run_queue.sh C

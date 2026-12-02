#!/usr/bin/env bash
# Author, 1 Dec 2026 ~21:45 (amendment 7): when muzone_frz_16bit_test_s2_e12d is DONE, stop launcher pgid 535292 between runs (and a run it may have just
# started, raw_adapter_own_8bit_test_s1_e7), release its claims, and restart lane A with the current run_queue.sh (muZone-F pilot, family G, family K first).
set -u
TOOLS="$(cd "$(dirname "$0")" && pwd)"; RUNS="$TOOLS/runs_main"
log() { echo "$(date '+%F %T') [amend7-A] $*" | tee -a "$RUNS/main.log"; }
log "waiting for muzone_frz_16bit_test_s2_e12d, then lane A switches to amendment 7"
until [ -f "$RUNS/muzone_frz_16bit_test_s2_e12d/DONE" ]; do sleep 1; done
kill -TERM -- -535292 2>/dev/null; pkill -TERM -f -- "raw_adapter_own_8bit_test_s1_e7/config.py" 2>/dev/null; sleep 10
kill -KILL -- -535292 2>/dev/null; pkill -KILL -f -- "raw_adapter_own_8bit_test_s1_e7/config.py" 2>/dev/null; sleep 2
if [ -f "$RUNS/raw_adapter_own_8bit_test_s1_e7/CLAIMED" ] && [ ! -f "$RUNS/raw_adapter_own_8bit_test_s1_e7/DONE" ]; then rm -f "$RUNS/raw_adapter_own_8bit_test_s1_e7/CLAIMED"; log "released raw_adapter_own_8bit_test_s1_e7"; fi
log "old launcher (pgid 535292) stopped; lane A restarts"
cd "$TOOLS/.."; exec bash paper_tools/run_queue.sh A

#!/usr/bin/env bash
# Detached run queue, one job at a time per lane through protocol.py (thermal guard; machine lock unless the lane is B).
# Plan of 1 Dec 2026 (author): 26 runs; dropped before any of their results existed: PASCAL normal / over-exposed, the 4-bit
# extension, every 6-bit row, frozen full muZone (PREDECLARED.md, amendment 2).
#   (1 Dec ~01:00, author: 4 workers in every lane; runs before that used 2)
#   lane A (machine lock): 4-bit rate study -> PASCAL low -> then frozen + codec if lane B has not done them
#   lane C (started when lane B ends, if two lanes are kept): lane A's list in parallel
#   lane B (PARALLEL TEST, author-approved, measured; 4 workers): frozen backbone -> codec. Stop it to fall back to one lane:
#   lane A then trains whatever lane B left (claims of a dead launcher are released).
# 1 Dec ~21:45 (author, amendment 7): both lanes first run the muZone-F pilot, family G if it passes, family K.
# 2 Dec ~00:55 (author, amendment 8): muZone-D pilot and family H come first, then amendment 7, then H re-checked.
# 2 Dec ~01:10 (author, amendment 9): muZone-D2 pilot (only if D failed) and family H2 after amendment 8.
# 2 Dec ~01:12 (author, amendment 9 revised): D2 pilot runs in parallel with D (not only if D fails); pilot_choice.py picks H / H2.
# 2 Dec ~10:00 (author, amendment 10): after the 08:26 power cut: both lanes run the recipe pilots (b, c), then family R under the
#   chosen recipe (replaces family H's test runs), then the other declared runs. Family H's seeds 1-2 are not run unless a is chosen.
# Start: setsid nohup bash paper_tools/run_queue.sh A|B|C [PID_TO_WAIT_FOR [LAUNCHER_PIDS_TO_STOP...]] > runs_main/queueX.log 2>&1 &
set -u
TOOLS="$(cd "$(dirname "$0")" && pwd)"; cd "$TOOLS/../mmdetection_github"
PY=~/miniconda3/envs/openmmlab/bin/python
RUNS="$TOOLS/runs_main"; INIT="$TOOLS/runs_tune/chosen_init.json"
LANE="${1:?lane A or B}"; shift
log() { echo "$(date '+%F %T') [queue $LANE] $*" | tee -a "$RUNS/main.log"; }

# hand-over: wait for a training process still owned by an old launcher, then stop that launcher between runs
WAIT_PID="${1:-}"; shift || true
if [ -n "$WAIT_PID" ]; then
  log "waiting for training process $WAIT_PID (old launcher) to finish"
  while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 1; done
  for p in "$@"; do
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
run()  { release_stale; PREEVAL_WORKERS=4 nice -n 10 $PY ../paper_tools/preeval.py --split test --epochs 12 --lr-decay --init-json "$INIT" "$@"; }
run4() { release_stale; PREEVAL_WORKERS=4 nice -n 10 $PY ../paper_tools/preeval.py --split test --epochs 12 --lr-decay --init-json "$INIT" "$@"; }
new_families() {                                              # families started on 1 Dec: 4 workers
  run4 --frozen --seeds 0 1 2 --runs direct:16 raw_adapter:16 muzone_s:16     # family D (3 rows)
  run4 --seeds 0 1 2 --runs muzone_s:16:c4L                                    # family E (learned sensor codec)
}
amend7_pilot() { release_stale; PREEVAL_WORKERS=4 nice -n 10 $PY ../paper_tools/preeval.py --split fold0 --epochs 12 --lr-decay --init-json "$INIT" --frozen --seeds 0 --runs raw_adapter:16 muzone_f:16 direct_f:16; }
family_g() {                                                  # amendment 7: only if the muZone-F pilot passed (PENDING: checked again later)
  if r=$($PY "$TOOLS/pilot_rule_g.py"); then log "pilot G: $r -> family G"; run4 --frozen --seeds 0 1 2 --runs muzone_f:16 direct_f:16
  else log "pilot G: $r -> no family G (now)"; fi
}
amend7() { amend7_pilot; family_g; run --seeds 0 1 2 --runs raw_adapter:16:n4mu3.63; family_g; }   # pilot, G, family K, G again
family_h() {                                                  # amendment 8: only if the muZone-D pilot passed (PENDING: checked again later)
  if r=$($PY "$TOOLS/pilot_rule_h.py"); then log "pilot H: $r -> family H"; run4 --frozen --seeds 0 1 2 --runs muzone_d:16 direct_d:16
  else log "pilot H: $r -> no family H (now)"; fi
}
amend8() { release_stale; PREEVAL_WORKERS=4 nice -n 10 $PY ../paper_tools/preeval.py --split fold0 --epochs 12 --lr-decay --init-json "$INIT" --frozen --seeds 0 --runs muzone_d:16 direct_d:16; family_h; }
family_h2() {                                                 # amendment 9: only if the muZone-D2 pilot passed
  if r=$($PY "$TOOLS/pilot_rule_h.py" muzone_d2); then log "pilot H2: $r -> family H2"; run4 --frozen --seeds 0 1 2 --runs muzone_d2:16 direct_d2:16
  else log "pilot H2: $r -> no family H2 (now)"; fi
}
amend9() {                                                    # amendment 9: D2 pilot only if muZone-D's pilot FAILED (exit 1)
  $PY "$TOOLS/pilot_rule_h.py" > /dev/null; [ $? -eq 1 ] || return 0
  release_stale; PREEVAL_WORKERS=4 nice -n 10 $PY ../paper_tools/preeval.py --split fold0 --epochs 12 --lr-decay --init-json "$INIT" --frozen --seeds 0 --runs muzone_d2:16; family_h2
}
pilot_d2() { release_stale; PREEVAL_WORKERS=4 nice -n 10 $PY ../paper_tools/preeval.py --split fold0 --epochs 12 --lr-decay --init-json "$INIT" --frozen --seeds 0 --runs muzone_d2:16; }
pilot_d()  { release_stale; PREEVAL_WORKERS=4 nice -n 10 $PY ../paper_tools/preeval.py --split fold0 --epochs 12 --lr-decay --init-json "$INIT" --frozen --seeds 0 --runs muzone_d:16 direct_d:16; }
family_choice() {                                             # amendment 9 (revised): H, H2 or none, from both pilots
  r=$($PY "$TOOLS/pilot_choice.py"); case "$r" in
    H2*) log "pilot choice: $r -> family H2"; run4 --frozen --seeds 0 1 2 --runs muzone_d2:16 direct_d2:16 ;;
    H*)  log "pilot choice: $r -> family H";  run4 --frozen --seeds 0 1 2 --runs muzone_d:16 direct_d:16 ;;
    *)   log "pilot choice: $r -> no test family (now)" ;;
  esac
}
pilot_r() {                                                   # amendment 10: recipes b and c, fold0 pilots (a already run)
  release_stale; PREEVAL_WORKERS=4 nice -n 10 $PY ../paper_tools/preeval.py --split fold0 --epochs 7 --no-decay --recipe b --init-json "$INIT" --frozen --seeds 0 --runs raw_adapter:16 muzone_d:16
  release_stale; PREEVAL_WORKERS=4 nice -n 10 $PY ../paper_tools/preeval.py --split fold0 --epochs 12 --lr-decay --recipe c --init-json "$INIT" --frozen --seeds 0 --runs raw_adapter:16 muzone_d:16
}
family_r() {                                                  # amendment 10: family R under the chosen recipe (PENDING: next pass)
  r=$($PY "$TOOLS/recipe_choice.py"); case "$r" in
    a*) log "recipe choice: $r -> family R, recipe a"; run4 --frozen --seeds 0 1 2 --runs muzone_d:16 direct_d:16 raw_adapter:16 ;;
    b*) log "recipe choice: $r -> family R, recipe b"; run4 --frozen --recipe b --epochs 7 --no-decay --seeds 0 1 2 --runs muzone_d:16 direct_d:16 raw_adapter:16 ;;
    c*) log "recipe choice: $r -> family R, recipe c"; run4 --frozen --recipe c --seeds 0 1 2 --runs muzone_d:16 direct_d:16 raw_adapter:16 ;;
    *)  log "recipe choice: $r -> family R waits" ;;
  esac
}
R4="direct:16:n4mu0 direct:16:n4mu255 direct:16:n4mu37 direct:16:n4mu3.63 muzone_s:16:n4mu3.63 raw_adapter:16:n4mu0"
for pass in 1 2; do
  if [ "$LANE" = C ]; then                                    # lane B's follow-up: lane A's list in parallel
    log "pass $pass: lane A's list in parallel (claims keep A and C on different runs)"
    export PROTOCOL_PARALLEL_TEST=1
    # 2 Dec ~01:20 (author): lane A trains the chosen test family (H or H2); lane C trains every other declared run
    pilot_r; family_r                                           # 2 Dec ~10:00 (author, amendment 10): recipe pilots, then family R
    family_g                                                    # G only if its pilot passed (it failed: logs and skips)
    run --seeds 0 1 2 --runs raw_adapter:16:n4mu3.63            # family K
    run --seeds 0 1 2 --runs raw_adapter:8 --epochs 7 --no-decay --own-recipe                 # job 6 (family J) seeds 1-2
    run4 --seeds 0 1 2 --runs muzone_s:16:c4L                   # family E (codec) seeds 1-2
    run --seeds 0 1 2 --runs $R4                                # rate leftovers (incl. deferred RAW-Adapter linear s2)
    run --dataset pascal_low --seeds 0 1 2 --runs direct:8 raw_adapter:8 muzone_s:8
    new_families                                                # frozen leftovers (incl. deferred muZone-S frozen s2)
    family_r                                                    # pass 2 / leftovers
  elif [ "$LANE" = B ]; then
    log "pass $pass: frozen backbone, learned codec (parallel lane, 4 workers)"
    export PROTOCOL_PARALLEL_TEST=1
    new_families
  else
    log "pass $pass: family F if the pilot passed, job 6, codec (lane C runs it from ~18:00), 4-bit rate study, PASCAL low, frozen left"
    if r=$($PY "$TOOLS/pilot_rule.py"); then log "pilot rule: $r -> family F first"; run4 --frozen --seeds 0 1 2 --runs muzone:16
    else log "pilot rule: $r -> no family F"; fi
    pilot_r; family_r; family_g; run --seeds 0 1 2 --runs raw_adapter:16:n4mu3.63   # 2 Dec ~10:00 (amendment 10): recipe pilots, family R first; H held
    run --seeds 0 1 2 --runs raw_adapter:8 --epochs 7 --no-decay --own-recipe                 # job 6 seeds left by lane C
    run4 --seeds 0 1 2 --runs muzone_s:16:c4L                                    # family E (author 1 Dec: ahead of the rate leftovers)
    run --seeds 0 1 2 --runs $R4
    run --seeds 0 1 2 --runs raw_adapter:8 --epochs 7 --no-decay --own-recipe                 # job 6 (family J): RAW-Adapter's own recipe
    run --dataset pascal_low --seeds 0 1 2 --runs direct:8 raw_adapter:8 muzone_s:8
    new_families
  fi
done
log "queue finished"

#!/usr/bin/env bash
# Paper 2 (exploratory, author 2 Dec 2026 ~11:05): muZone-E fold-0 pilots (frozen, seed 0, recipe a) in the parallel lane; NEVER the
# test split. Then this lane joins paper 1's queue as lane C. Nothing here enters paper 1.
set -u
TOOLS="$(cd "$(dirname "$0")" && pwd)"; cd "$TOOLS/../mmdetection_github"
echo "$(date '+%F %T') [paper2-C] muZone-E pilots start (fold0 only, exploratory)" >> "$TOOLS/runs_main/main.log"
PROTOCOL_PARALLEL_TEST=1 PREEVAL_WORKERS=4 nice -n 10 ~/miniconda3/envs/openmmlab/bin/python ../paper_tools/preeval.py --split fold0 \
  --epochs 12 --lr-decay --init-json "$TOOLS/runs_tune/chosen_init.json" --frozen --seeds 0 \
  --runs muzone_e:16 direct_e:16 muzone_enocnr:16 muzone_enowb:16
echo "$(date '+%F %T') [paper2-C] muZone-E pilots finished; lane C joins paper 1" >> "$TOOLS/runs_main/main.log"
cd "$TOOLS/.." && exec bash paper_tools/run_queue.sh C

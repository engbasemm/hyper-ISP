#!/usr/bin/env bash
# Amendment 10: per-epoch fold-0 validation mAP (frozen, seed 0) of RAW-Adapter and muZone-D under recipes a / b / c,
# and the gap muZone-D - RAW-Adapter within each recipe. Then the choice rule's current state.
cd "$(dirname "$0")/runs_preeval"; date '+%F %T'
vals() { f=$(ls -t $1/*/*.log 2>/dev/null | head -1); [ -n "$f" ] && grep -o 'pascal_voc/mAP: [0-9.]*' $f | awk '{printf "%.1f ", $2*100}'; }
now()  { f=$(ls -t $1/*/*.log 2>/dev/null | head -1); [ -n "$f" ] && grep -o 'Epoch(train) *\[[0-9]*\]\[ *[0-9]*/[0-9]*\]' $f | tail -1 | grep -o '\[.*'; }
printf "%-16s" "epoch"; for e in $(seq 1 12); do printf "%6s" $e; done; printf "   now\n"
for rc in "a:_f0_s0_e12d" "b:_rb_f0_s0_e7" "c:_rc_f0_s0_e12d"; do
  r=${rc%%:*}; sfx=${rc#*:}
  ra=($(vals raw_adapter_frz_16bit$sfx)); d=($(vals muzone_d_frz_16bit$sfx))
  for row in "RA ${r}:raw_adapter" "muZone-D ${r}:muzone_d"; do
    lab=${row%%:*}; m=${row#*:}; v=($(vals ${m}_frz_16bit$sfx))
    printf "%-16s" "$lab"; for e in $(seq 0 11); do printf "%6s" "${v[$e]:--}"; done; printf "   %s\n" "$(now ${m}_frz_16bit$sfx)"
  done
  printf "%-16s" "  D - RA"; for e in $(seq 0 11); do
    [ -n "${d[$e]:-}" ] && [ -n "${ra[$e]:-}" ] && printf "%6s" "$(awk -v a=${d[$e]} -v b=${ra[$e]} 'BEGIN{printf "%+.1f", a-b}')" || printf "%6s" ""; done; echo
done
~/miniconda3/envs/openmmlab/bin/python ../recipe_choice.py

#!/usr/bin/env bash
# Per-epoch validation mAP (fold 0, frozen backbone, seed 0) of the pilot runs, with the gap to RAW-Adapter at the same epoch.
cd "$(dirname "$0")/runs_preeval"; date '+%F %T'
ra=($(f=$(ls -t raw_adapter_frz_16bit_f0_s0_e12d/*/*.log | head -1); grep -o 'pascal_voc/mAP: [0-9.]*' $f | awk '{printf "%.1f ", $2*100}'))
printf "%-13s" "epoch"; for e in $(seq 1 12); do printf "%6s" $e; done; printf "   now\n"
for r in raw_adapter muzone_d2 muzone_d direct_d muzone_f muzone muzone_s; do
  f=$(ls -t ${r}_frz_16bit_f0_s0_e12d/*/*.log 2>/dev/null | head -1); [ -z "$f" ] && continue
  v=($(grep -o 'pascal_voc/mAP: [0-9.]*' $f | awk '{printf "%.1f ", $2*100}'))
  printf "%-13s" "$r"; for e in $(seq 0 11); do printf "%6s" "${v[$e]:--}"; done
  printf "   %s\n" "$(grep -o 'Epoch(train) *\[[0-9]*\]\[[0-9]*/[0-9]*\]' $f | tail -1 | grep -o '\[.*')"
  if [ "$r" != raw_adapter ] && [ ${#v[@]} -gt 0 ]; then printf "%-13s" "  gap to RA"; for e in $(seq 0 11); do
    [ -n "${v[$e]}" ] && printf "%6s" "$(awk -v a=${v[$e]} -v b=${ra[$e]} 'BEGIN{printf "%+.1f", a-b}')" || printf "%6s" ""; done; echo; fi
done

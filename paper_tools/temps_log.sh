#!/usr/bin/env bash
# Detached temperature log (record only; the thermal guard is in protocol.py). Runs while the queue process $1 is alive.
L="$(dirname "$0")/runs_main/temps_queue.log"
while kill -0 "$1" 2>/dev/null; do
  g=$(nvidia-smi --query-gpu=temperature.gpu,memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ' ')
  c=$(sensors | awk '/Package/{gsub(/[+°C]/,"",$4); print int($4)}')
  j=$(ps -eo args | grep -c "[t]ools/train.py.*runs_\(main\|preeval\)")
  IFS=, read gt gm gu <<< "$g"; echo "$(date '+%F %T') GPU ${gt}C mem ${gm}MiB util ${gu}% CPU ${c}C train-procs $j" >> "$L"; sleep 30
done

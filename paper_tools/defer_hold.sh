#!/usr/bin/env bash
# Holds CLAIMED on two runs so lane A starts job 6 and lane B the codec next (author, 1 Dec 2026, ~14:40). Exits once both have
# been claimed by a real launcher; release_stale then frees the two deferred runs for pass 2. No result or analysis changes.
cd "$(dirname "$0")/runs_main"
while true; do
  a=$(ls -d raw_adapter_own*/CLAIMED 2>/dev/null | head -1); b=$(ls -d *c4L*/CLAIMED 2>/dev/null | head -1)
  [ -n "$a" ] && [ -n "$b" ] && break
  sleep 30
done
echo "$(date '+%F %T') [defer] job 6 and codec started; deferred runs released for pass 2" >> main.log

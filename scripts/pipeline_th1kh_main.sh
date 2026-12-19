#!/usr/bin/env bash
# Main queue renders the reference and seed 0. Copy the seed 1 and 2 videos from the other workers.
# Every condition is evaluated here as soon as its 50 videos (and clean_ref's) are present.
#   setsid -f bash scripts/pipeline_th1kh_main.sh >> logs/pipeline_main.log 2>&1 < /dev/null
# (own log: the first render still holds logs/pipeline_th1kh.log open without O_APPEND and
#  would overwrite anything appended there)
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
export DS=th1kh
V="$ROOT/videos/$DS"
N=50
echo "=== [$(date '+%F %T')] main queue (split rendering) started"

complete() { [ "$(ls "$V/$1"/[0-9][0-9][0-9][0-9].mp4 2>/dev/null | wc -l)" -ge $N ]; }
summary() { "$MUTE_PY" scripts/aggregate.py --dataset "$DS" > /dev/null 2>&1 || true; }

# 1. let the running clean_ref+mute_s0 render finish, then render clean_s0 in the background
while pgrep -f "[r]ender_hallo.py --jobs .*jobs_clean_ref_mute_s0" > /dev/null; do sleep 60; done
echo "=== [$(date '+%F %T')] clean_ref+mute_s0 render finished"
( bash scripts/run.sh render clean_s0 || echo "!!! FAILED: render clean_s0" ) &
render_pid=$!

# 2. evaluate each condition once it is complete (clean_ref first: it is everyone's reference)
pending="clean_ref mute_s0 mute_s1 mute_s2 clean_s0 clean_s1 clean_s2"
while [ -n "$pending" ]; do
  progressed=0
  for c in $pending; do
    if complete "$c" && { [ "$c" = clean_ref ] || [ -s "$ROOT/results/$DS/clean_ref/syncnet_summary.csv" ]; }; then
      bash scripts/run.sh eval_video "$c" || echo "!!! FAILED (continuing): eval_video $c"
      summary
      pending=$(echo "$pending" | tr ' ' '\n' | grep -vx "$c" | tr '\n' ' ' | sed 's/ *$//')
      progressed=1
      break
    fi
  done
  [ $progressed = 1 ] || sleep 120
done
wait "$render_pid"
summary
echo "=== PIPELINE DONE $(date '+%F %T')"

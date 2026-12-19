#!/usr/bin/env bash
# Full TalkingHead-1KH queue for one GPU, in priority order. Safe to restart:
# protection is skipped when all 50 outputs exist, renders skip finished videos.
# Measured on an RTX 4090: protection ~7 s/clip; Hallo ~28.5 s per 16-frame clip,
# i.e. ~3.2 h per 50-video condition (243.5 s of audio in total).
#   setsid -f bash scripts/pipeline_th1kh.sh > logs/pipeline_th1kh.log 2>&1 < /dev/null
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
export DS=th1kh
R="bash scripts/run.sh"
SEEDS="0 1 2"

fatal() { "$@" || { echo "!!! FAILED: $*"; exit 1; }; }
soft()  { "$@" || echo "!!! FAILED (continuing): $*"; }
summary() { "$MUTE_PY" scripts/aggregate.py --dataset "$DS" || true; }

for s in $SEEDS; do
  n=$(ls "$ROOT"/outputs/$DS/seed$s/*/*/*_adv.wav 2>/dev/null | wc -l)
  if [ "$n" -ge 50 ]; then echo "protect seed $s: $n outputs, skip"; else fatal $R protect "$s"; fi
done
for s in $SEEDS; do
  [ -s "$ROOT/results/$DS/mute_s$s/audio_summary.csv" ] || soft $R eval_audio "$s"
done
summary

fatal $R render clean_ref mute_s0
soft $R eval_video clean_ref
soft $R eval_video mute_s0
summary

fatal $R render mute_s1 mute_s2
soft $R eval_video mute_s1
soft $R eval_video mute_s2
summary

fatal $R render clean_s0 clean_s1 clean_s2
for s in $SEEDS; do soft $R eval_video "clean_s$s"; done
summary
echo "=== PIPELINE DONE $(date '+%F %T')"

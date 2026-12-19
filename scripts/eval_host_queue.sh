#!/usr/bin/env bash
# Evaluation-only queue on a render host. Runs the full setup (MUTE venv + repo),
# drops in the SyncNet/S3FD weights pre-copied to $ROOT/staging (the Oxford server is slow),
# then evaluates the given conditions in parallel (each eval uses its own tempfile dirs).
# Needs videos/$DS/{clean_ref,<cond>} and data/$DS/gt_videos in place.
#   setsid -f bash scripts/eval_host_queue.sh clean_s1 clean_s2 >> logs/eval_queue.log 2>&1 < /dev/null
set -uo pipefail
cd "$(dirname "$0")/.."
echo "=== [$(date '+%F %T')] eval host queue: $*"

ROLE=full bash scripts/00_setup_env.sh > logs/setup_full.log 2>&1 &
setup=$!
# the weights go in once the pinned MUTE checkout is done, i.e. when setup reaches its next step
while kill -0 $setup 2> /dev/null && ! grep -q "python 3.10 + venvs" logs/setup_full.log; do sleep 2; done
sd=MUTE/eval/syncnet
mkdir -p $sd/data $sd/detectors/s3fd/weights
[ -s staging/syncnet_v2.model ] && mv staging/syncnet_v2.model $sd/data/
[ -s staging/sfd_face.pth ] && mv staging/sfd_face.pth $sd/detectors/s3fd/weights/
wait $setup || { echo "!!! FAILED: setup (see logs/setup_full.log)"; exit 1; }
echo "=== [$(date '+%F %T')] setup done"

pids=()
for c in "$@"; do
  ( bash scripts/run.sh eval_video "$c" > "logs/eval_$c.log" 2>&1 || echo "!!! FAILED: eval_video $c" ) &
  pids+=($!)
done
wait "${pids[@]}"
echo "=== EVAL QUEUE DONE $(date '+%F %T')"

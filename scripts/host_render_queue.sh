#!/usr/bin/env bash
# Render-only worker for a second/third GPU host: set up (ROLE=render), then render the
# given conditions one after another. Inputs (data/<DS>/{portraits,clean_audio},
# outputs/<DS>/seed<k>) are copied in from the main host beforehand.
#   setsid -f bash scripts/host_render_queue.sh mute_s1 clean_s1 > logs/host_queue.log 2>&1 < /dev/null
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
export DS="${DS:-th1kh}"
echo "=== [$(date '+%F %T')] host queue on $(hostname): $*"
ROLE=render bash scripts/00_setup_env.sh || { echo "!!! FAILED: setup"; exit 1; }
for cond in "$@"; do
  bash scripts/run.sh render "$cond" || { echo "!!! FAILED: render $cond"; exit 1; }
done
echo "=== HOST QUEUE DONE $(date '+%F %T')"

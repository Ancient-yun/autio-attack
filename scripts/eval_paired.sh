#!/usr/bin/env bash
# Seed-paired variant of the reference-based metrics (2026-12-07).
# Paper §5.1: the three seeds cover "stochasticity from diffusion sampling and PGD initialization",
# so each seed's protected render is compared with the clean render of the SAME seed
# (mute_s<k> vs clean_s<k>) instead of the single seed-42 clean_ref used by run.sh.
# SyncNet does not use a reference, so only M-LMD and FID/FVD/E-FID are recomputed.
#   setsid -f bash scripts/eval_paired.sh 0 1 2 >> logs/eval_paired.log 2>&1 < /dev/null
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
DS="${DS:-th1kh}"
V="$ROOT/videos/$DS"
echo "=== [$(date '+%F %T')] paired eval seeds: $*"
cd "$ROOT/MUTE"
pids=()
for k in "$@"; do
  out="$ROOT/results/${DS}_paired/mute_s$k"; mkdir -p "$out"
  (
    "$MUTE_PY" eval/evaluate_mlmd.py --ref_dir "$V/clean_s$k" --gen_dir "$V/mute_s$k" \
      --output_csv "$out/mlmd.csv" > "$out/mlmd.log" 2>&1 || echo "!!! FAILED: mlmd s$k"
    "$MUTE_PY" eval/evaluate_fid.py --ref_dir "$V/clean_s$k" --gen_dir "$V/mute_s$k" \
      --metrics fid fvd efid --output_csv "$out/fid.csv" > "$out/fid.log" 2>&1 || echo "!!! FAILED: fid s$k"
  ) &
  pids+=($!)
done
wait "${pids[@]}"
echo "=== PAIRED EVAL DONE $(date '+%F %T')"

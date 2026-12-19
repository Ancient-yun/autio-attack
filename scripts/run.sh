#!/usr/bin/env bash
# Stage runner for the MUTE reproduction. DS selects the dataset (default th1kh).
#   bash scripts/run.sh protect <seed>          MUTE protection of data/$DS/protect_in
#   bash scripts/run.sh render <cond>...        Hallo videos (clean_ref, clean_s<k>, mute_s<k>)
#   bash scripts/run.sh eval_video <cond>       SyncNet; for non-reference conds also M-LMD and
#                                               FID/FVD/E-FID vs clean_ref, M-LMD vs real clips
#   bash scripts/run.sh eval_audio <seed>       WER / STOI / PESQ of the protected audio
set -euo pipefail
source "$(dirname "$0")/env.sh"
DS="${DS:-th1kh}"
stage="$1"; shift
RES="$ROOT/results/$DS"
mkdir -p "$RES" "$ROOT/logs"
echo "=== [$(date '+%F %T')] $stage $* (DS=$DS)"

case "$stage" in
  protect)
    seed="$1"; shift
    cd "$ROOT/MUTE"
    "$MUTE_PY" "$ROOT/scripts/protect_seeded.py" --seed "$seed" \
      --dataset_dir "$ROOT/data/$DS/protect_in" --output_dir "$ROOT/outputs/$DS/seed$seed" "$@"
    ;;
  render)
    jobs="$ROOT/videos/$DS/jobs_$(IFS=_; echo "$*").json"
    mkdir -p "$ROOT/videos/$DS"
    py="$MUTE_PY"; [ -x "$py" ] || py=python3   # render-only hosts have no mute venv; make_jobs is stdlib-only
    "$py" "$ROOT/scripts/make_jobs.py" --dataset "$DS" --conds "$@" --out "$jobs"
    cd "$ROOT/hallo"
    "$HALLO_PY" "$ROOT/scripts/render_hallo.py" --jobs "$jobs" --log "$ROOT/videos/$DS/render_log.jsonl"
    ;;
  eval_video)
    cond="$1"; out="$RES/$cond"; mkdir -p "$out"
    cd "$ROOT/MUTE"
    "$MUTE_PY" eval/syncnet/evaluate_syncnet.py --data_root "$ROOT/videos/$DS" \
      --mode method --method "$cond" --output_csv "$out/syncnet.csv"
    if [ "$cond" != clean_ref ]; then
      "$MUTE_PY" eval/evaluate_mlmd.py --ref_dir "$ROOT/videos/$DS/clean_ref" \
        --gen_dir "$ROOT/videos/$DS/$cond" --output_csv "$out/mlmd.csv"
      "$MUTE_PY" eval/evaluate_fid.py --ref_dir "$ROOT/videos/$DS/clean_ref" \
        --gen_dir "$ROOT/videos/$DS/$cond" --metrics fid fvd efid --output_csv "$out/fid.csv"
    fi
    if [ -d "$ROOT/data/$DS/gt_videos" ]; then
      "$MUTE_PY" eval/evaluate_mlmd.py --ref_dir "$ROOT/data/$DS/gt_videos" \
        --gen_dir "$ROOT/videos/$DS/$cond" --output_csv "$out/mlmd_vs_real.csv"
    fi
    ;;
  eval_audio)
    seed="$1"
    "$MUTE_PY" "$ROOT/scripts/eval_audio.py" --clean_dir "$ROOT/data/$DS/clean_audio" \
      --adv_root "$ROOT/outputs/$DS/seed$seed" --output_csv "$RES/mute_s$seed/audio.csv"
    ;;
  *) echo "unknown stage $stage"; exit 2 ;;
esac
echo "=== [$(date '+%F %T')] done $stage $*"

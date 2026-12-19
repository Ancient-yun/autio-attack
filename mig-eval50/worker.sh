#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
id=$1
case "$id" in 0063|0072|0031|0032) ;; *) exit 64;; esac
[[ "$(hostname -s)" = jupyter-mute-fb-$id-* ]]
exec </dev/null 9>"logs/$id.lock"
flock -n 9 || exit 77
exec >>"logs/worker-$id.log" 2>&1
trap 'echo RESULT=$? "$(date -Is)"' EXIT
date -Is
hostname
nvidia-smi -L
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export FB_DATA="$PWD/prep" FB_WEIGHTS="$(cd ../.. && pwd)/data/a86-full-20261214-1117"
export PYTHONPATH="$(cd ../.. && pwd)/code/a86-full-20261214-1117/video"
export HF_HOME="$PWD/cache/$id/hf"
clips=$(env/bin/python -c 'from devlib import *;print(" ".join(slots[where()]))')
test -n "$clips"
echo "CLIPS $clips"
if [[ ! -e faces.ready ]]; then
    (
      flock 8
      if [[ ! -e faces.ready ]]; then
        bash prepare_dev.sh faces
        touch faces.ready
      fi
    ) 8>logs/prepare.lock
fi
run_clip() (
    set -euo pipefail
    clip="$1"
    dir="out/$clip"
    mkdir -p "$dir"
    if [[ -f "$dir/complete.ok" ]]; then exit 0; fi
    echo "START $clip $(date -Is)"
    if [[ ! -f "prep/$clip/separation.json" ]]; then
        (export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1;source sep_env/bin/activate;python -u separate_dev.py "$id" C "$clip") >>"logs/sep-$clip.log" 2>&1
    fi
    if [[ ! -f "$dir/donor-render.json" ]]; then env/bin/python -u render_dev.py "$clip" donor; fi
    if [[ ! -f "$dir/fit.ok" ]]; then
        env/bin/python -u fit_dev.py "$clip"
        touch "$dir/fit.ok"
    fi
    if [[ ! -f "$dir/sep.ok" ]]; then
        (export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1;source sep_env/bin/activate;python -u separate_dev.py "$clip" MH) >>"logs/sep-$clip.log" 2>&1
        touch "$dir/sep.ok"
    fi
    env/bin/python -u render_dev.py "$clip" C M H
    if [[ ! -f "$dir/quality.json" ]];then
        (export CUDA_VISIBLE_DEVICES="";measure_env/bin/python -u quality_dev.py "$clip") >>"logs/quality-$clip.log" 2>&1
    fi
    if [[ ! -f "$dir/sync.ok" ]];then bash sync_dev.sh "$clip" >>"logs/sync-$clip.log" 2>&1;fi
    env/bin/python -u archive.py "$clip"
    touch "$dir/complete.ok"
    echo "COMPLETED $clip $(date -Is)"
)
failed=0
for k in $clips; do
    set +e
    run_clip "$k"
    rc=$?
    set -e
    if (( rc != 0 )); then
        echo "FAILED $k $rc $(date -Is)"
        failed=1
    fi
done
exit "$failed"

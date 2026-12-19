#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
id="$1"
case "$id" in 0063|0072|0031|0032) ;; *) exit 64;; esac
[[ -f ready.ok && "$(hostname -s)" = jupyter-fb-*-"$id"-* ]]
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
arm=$(env/bin/python -c 'from devlib import *; import sys; assert where()==sys.argv[1]; print(SPEC["arms"][0])' "$id")
case "$arm" in
    P) fit=fit_pure.py ;;
    D) fit=fit_multi.py ;;
    *) exit 64 ;;
esac
exec </dev/null 9>"logs/$id.lock"
flock -n 9 || exit 77
exec >>"logs/worker-$id.log" 2>&1
trap 'echo RESULT=$? "$(date -Is)"' EXIT
date -Is
hostname
nvidia-smi -L
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export FB_DATA="$PWD/prep" FB_WEIGHTS="$(cd ../.. && pwd)/data/a86-full-20261214-1117"
export PYTHONPATH="$(cd ../.. && pwd)/code/a86-full-20261214-1117/video"
export HF_HOME="$PWD/cache/$id/hf"
clips=$(env/bin/python -c 'from devlib import *;print(" ".join(slots[where()]))')
test -n "$clips"
echo "CLIPS $clips"
env/bin/python -c 'import fit_pure as f; f.validate_gpu(); assert f.INDICES == (1,3,5,7)'
for k in $clips; do
    dir="out/$k"
    if [[ -f "$dir/complete.ok" ]]; then continue; fi
    echo "START $k $(date -Is)"
    if [[ ! -f "$dir/fit.ok" ]]; then
        env/bin/python -u render_dev.py "$k" donor
        env/bin/python -u "$fit" "$k"
        touch "$dir/fit.ok"
    fi
    if [[ ! -f "$dir/sep.ok" ]]; then
        (export CUDA_VISIBLE_DEVICES="";source sep_env/bin/activate;python -u separate_dev.py "$k" "$arm") >>"logs/sep-$k.log" 2>&1
        touch "$dir/sep.ok"
    fi
    if [[ ! -f "$dir/$arm-render.json" ]]; then env/bin/python -u render_dev.py "$k" "$arm"; fi
    if [[ ! -f "$dir/quality.json" ]]; then
        (export CUDA_VISIBLE_DEVICES="";measure_env/bin/python -u quality_dev.py "$k") >>"logs/quality-$k.log" 2>&1
    fi
    if [[ ! -f "$dir/sync.ok" ]]; then bash sync_dev.sh "$k" >>"logs/sync-$k.log" 2>&1; fi
    env/bin/python -u archive.py "$k"
    touch "$dir/complete.ok"
    echo "COMPLETED $k $(date -Is)"
done

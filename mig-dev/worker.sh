#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
id=$1
[[ "$(hostname -s)" = jupyter-mute-fb-$id-* ]]
case "$id" in
0063) clips="0036 0047";;
0031) clips="0077 0065";;
0032) clips="0037 0058";;
0072) clips="0020 0040";;
*) exit 64;;
esac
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
for clip in $clips;do
    mkdir -p "out/$clip"
    if [ -f "out/$clip/complete.ok" ];then continue;fi
    echo "START $clip $(date -Is)"
    if [ ! -f "out/$clip/donor-render.json" ];then
        env/bin/python -u render_dev.py "$clip" donor
    fi
    if [ ! -f "out/$clip/fit.ok" ];then
        env/bin/python -u fit_dev.py "$clip"
        touch "out/$clip/fit.ok"
    fi
    if [ ! -f "out/$clip/sep.ok" ];then
        (export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1;source sep_env/bin/activate;python -u separate_dev.py "$clip" MHRUF) >>"logs/sep-$clip.log" 2>&1
        touch "out/$clip/sep.ok"
    fi
    env/bin/python -u render_dev.py "$clip" C M H R U F
    (export CUDA_VISIBLE_DEVICES="";measure_env/bin/python -u quality_dev.py "$clip") >>"logs/quality-$clip.log" 2>&1
    if ! bash sync_dev.sh "$clip" >>"logs/sync-$clip.log" 2>&1;then echo "SYNC_PENDING $clip";fi
    touch "out/$clip/complete.ok"
    echo "COMPLETED $clip $(date -Is)"
done

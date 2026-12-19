#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
clip=$1
[[ "$clip" =~ ^(0031|0032|0063|0072)$ && "$(hostname -s)" = jupyter-mute-fb-$clip-* ]]
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 PYTHONNOUSERSITE=1
exec </dev/null >>logs/$clip-post.log 2>&1
exec 8>"out/$clip/post.lock"
flock -n 8 || exit 74
trap 'echo RESULT=$? "$(date -Is)"' EXIT
date -Is
if [ "$#" -gt 1 ];then
    source sep_env/bin/activate
    CUDA_VISIBLE_DEVICES="" python -u separate.py "$clip" check
    exit
fi
test -f "out/$clip/fit.ok"
if [ ! -f "out/$clip/sep.ok" ];then
    (source sep_env/bin/activate; CUDA_VISIBLE_DEVICES="" python -u separate.py "$clip")
    touch "out/$clip/sep.ok"
fi
bash launch.sh "$clip" verify
env/bin/python verify.py "$clip"
touch "out/$clip/post.ok"

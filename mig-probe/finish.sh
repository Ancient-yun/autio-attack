#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
clip=$1
[[ "$clip" =~ ^(0031|0032|0063|0072)$ && "$(hostname -s)" = jupyter-mute-fb-$clip-* ]]
exec </dev/null >>"logs/$clip-finish.log" 2>&1
trap 'echo RESULT=$? "$(date -Is)"' EXIT
date -Is
flock -w 900 "out/$clip/run.lock" true
test -e "out/$clip/fit.ok"
bash post.sh "$clip"
test -e measure.ready
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONNOUSERSITE=1
measure_env/bin/python -u measure.py "$clip"
touch "out/$clip/complete.ok"

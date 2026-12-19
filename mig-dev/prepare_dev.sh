#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=""
export NUMBA_NUM_THREADS=1
exec </dev/null >>"logs/prep-$1.log" 2>&1
trap 'echo RESULT=$? "$(date -Is)"' EXIT
date -Is
if [[ "$1" == faces ]]; then
    face_env/bin/python -u prepare_dev.py
else
    source sep_env/bin/activate
    python -u separate_dev.py "$1" C
fi

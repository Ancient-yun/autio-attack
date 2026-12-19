#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
export PATH="$PWD/sep_env/bin:$PATH"
export S3FD_WEIGHT_PATH="$PWD/weights/sfd_face.pth"
export TORCH_FORCE_WEIGHTS_ONLY_LOAD=1
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1
face_env/bin/python -u sync_dev.py "$1"

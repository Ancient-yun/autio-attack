#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
exec </dev/null >>logs/measure_env.log 2>&1
trap 'echo RESULT=$? "$(date -Is)"' EXIT
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONNOUSERSITE=1
export PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_INPUT=1 PIP_RETRIES=1 PIP_DEFAULT_TIMEOUT=25
python -m venv measure_env
source measure_env/bin/activate
python -m pip install --progress-bar off 'numpy==1.26.4' 'mediapipe==0.10.21' 'pystoi==0.4.1' 'soundfile==0.13.1' 'imageio-ffmpeg==0.6.0' 'opencv-contrib-python==4.11.0.86'
python -m pip uninstall -y opencv-contrib-python
python -m pip install --progress-bar off --no-deps --force-reinstall 'opencv-contrib-python-headless==4.11.0.86'
python -c 'import mediapipe,soundfile,imageio_ffmpeg,pystoi'
touch measure.ready

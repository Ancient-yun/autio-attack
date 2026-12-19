#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
[[ "$(basename "$PWD")" = fb-dev8-20261218-0005 ]]
mkdir -p logs weights prep out
p=../fb-mig-20261217-2334
test -e "$p"/sep.ready
test -e "$p"/measure.ready
for x in env sep_env measure_env harmonic_flow_bridge mute_core.py visualize_lip_attn.py clips.csv protocol.json sep_models face.task;do
    test -e "$x" || ln -s "$p/$x" "$x"
done
cp -n ../vis-a40-pgd200-20261214-01/data/config.json .
mkdir -p pretrained_models/face_analysis/models
ln -sfn "$PWD/face.task" pretrained_models/face_analysis/models/face_landmarker_v2_with_blendshapes.task
exec </dev/null >>logs/setup.log 2>&1
trap 'echo RESULT=$? "$(date -Is)"' EXIT
export PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_INPUT=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m venv --system-site-packages face_env
source face_env/bin/activate
python -m pip install --progress-bar off --no-deps 'insightface==0.7.3' 'onnxruntime==1.22.1' 'onnx==1.17.0' easydict prettytable 'mediapipe==0.10.21' 'opencv-python-headless==4.11.0.86' 'albumentations==1.3.1' 'qudida==0.0.4' 'safetensors==0.5.3' 'python_speech_features==0.6' 'protobuf==4.25.8' 'imageio-ffmpeg==0.6.0' 'flatbuffers' 'soundfile==0.13.1'
python -c 'import torch,mediapipe,cv2;from insightface.app import FaceAnalysis'
touch face.ready

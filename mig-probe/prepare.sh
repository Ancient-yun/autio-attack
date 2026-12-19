#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
mkdir -p logs
exec 8>prepare.lock
flock 8
if test -e env.ready; then exit 0; fi
exec >>logs/install.log 2>&1
date -Iseconds
uname -m
nvidia-smi -L
python -V
python -c 'import sys,torch; print(sys.executable,torch.__version__,torch.cuda.device_count(),torch.cuda.get_device_properties(0))'
python -m venv --system-site-packages env
source env/bin/activate
export PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_INPUT=1 PIP_RETRIES=1 PIP_DEFAULT_TIMEOUT=15 PYTHONNOUSERSITE=1
packages=(diffusers==0.27.2 transformers==4.39.2 huggingface-hub==0.23.4 tokenizers==0.15.2 accelerate==0.28.0
          einops==0.8.1 soundfile==0.13.1 imageio-ffmpeg==0.6.0 safetensors==0.5.3 regex==2024.11.6)
if test -d wheels;then
    python -m pip install --no-index --find-links=wheels --no-deps --ignore-installed "$PWD"/wheels/*.whl
else
    python -m pip install --no-deps --only-binary=:all: --ignore-installed "${packages[@]}"
fi
export PYTHONPATH="$(cd ../.. && pwd)/code/a86-full-20261214-1117/video"
export FB_DATA="$(cd ../.. && pwd)/runs/vis-a40-pgd200-20261214-01/data" FB_WEIGHTS="$(cd ../.. && pwd)/data/a86-full-20261214-1117"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python -c 'import torch,imageio_ffmpeg,soundfile,gh200_video,mute_core,pilot;print(imageio_ffmpeg.get_ffmpeg_exe(),torch.__version__)'
date -Iseconds
touch env.ready

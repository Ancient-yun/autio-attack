#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
exec >>logs/sep-install.log 2>&1
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 PYTHONNOUSERSITE=1
export PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_INPUT=1 PIP_RETRIES=1 PIP_DEFAULT_TIMEOUT=25
python -m venv --system-site-packages sep_env
source sep_env/bin/activate
python -m pip install --progress-bar off --no-deps audio-separator==0.17.2 onnx2torch==1.5.14 imageio-ffmpeg==0.6.0
python -m pip install --progress-bar off 'onnxruntime>=1.18,<1.23' 'librosa==0.10.2.post1' 'resampy>=0.4' 'soundfile==0.13.1' 'pydub==0.25.1' 'samplerate==0.2.3' 'pystoi==0.4.1'
ln -sfn "$(python -c 'import imageio_ffmpeg;print(imageio_ffmpeg.get_ffmpeg_exe())')" sep_env/bin/ffmpeg
python -c 'from audio_separator.separator import Separator; from audio_separator.separator.architectures.mdx_separator import MDXSeparator'
touch sep.ready
echo READY

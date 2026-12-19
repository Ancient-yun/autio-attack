#!/usr/bin/env bash
# One-time setup for the MUTE reproduction on a lab GPU host. No sudo needed.
#   uv (user-local), static ffmpeg, pinned MUTE + Hallo sources, uv venvs,
#   Hallo checkpoints (11.3 GB) and the SyncNet weights.
# ROLE=full   (default) everything: protection, rendering, evaluation
# ROLE=render only what scripts/run.sh render needs (hallo venv + checkpoints)
# Works without curl (falls back to wget) and without git (GitHub tarballs).
# Wheels that need a C++ compiler (insightface) can be dropped into $ROOT/wheelhouse.
# Usage: [ROLE=render] bash ~/mute-repro/scripts/00_setup_env.sh   (idempotent)
set -euo pipefail
source "$(dirname "$0")/env.sh"
ROLE="${ROLE:-full}"

MUTE_COMMIT=e81594349129bf16a9b927fec90346ae2c374b9c
HALLO_COMMIT=8fd7c572a3d43c2a9c1a5473219ce4fc1b6e3ed2
TORCH_INDEX=https://download.pytorch.org/whl/cu121
UV_IDX=(--extra-index-url "$TORCH_INDEX" --index-strategy unsafe-best-match)
[ -d "$ROOT/wheelhouse" ] && UV_IDX+=(--find-links "$ROOT/wheelhouse")

mkdir -p "$ROOT"/{tools/bin,envs,data,logs}
cd "$ROOT"
step() { echo; echo "=== [$(date +%T)] $*"; }
fetch() {  # fetch URL FILE
  if command -v curl > /dev/null; then curl -sSL -o "$2" "$1"; else wget -q -O "$2" "$1"; fi
}
get_repo() {  # get_repo DIR GITHUB_SLUG COMMIT
  local dir=$1 slug=$2 commit=$3
  if command -v git > /dev/null; then
    [ -d "$dir/.git" ] || git clone -q "https://github.com/$slug.git" "$dir"
    git -C "$dir" checkout -q "$commit"
  elif [ ! -f "$dir/.commit" ]; then
    fetch "https://github.com/$slug/archive/$commit.tar.gz" "/tmp/$dir.tgz"
    mkdir -p "$dir" && tar -xzf "/tmp/$dir.tgz" -C "$dir" --strip-components=1 && rm -f "/tmp/$dir.tgz"
    echo "$commit" > "$dir/.commit"
  fi
}

step "uv (role=$ROLE)"
if [ ! -x "$HOME/.local/bin/uv" ]; then
  fetch https://astral.sh/uv/install.sh /tmp/uv-install.sh
  env UV_NO_MODIFY_PATH=1 sh /tmp/uv-install.sh
fi
uv --version

step "static ffmpeg"
if [ ! -x tools/bin/ffmpeg ]; then
  base=https://johnvansickle.com/ffmpeg/releases/ffmpeg-release-amd64-static.tar.xz
  fetch "$base" tools/ffmpeg.tar.xz
  fetch "$base.md5" tools/ffmpeg.tar.xz.md5
  (cd tools && echo "$(cut -d' ' -f1 ffmpeg.tar.xz.md5)  ffmpeg.tar.xz" | md5sum -c -)
  tar -xJf tools/ffmpeg.tar.xz -C tools
  d=$(ls -d tools/ffmpeg-*-amd64-static | head -1)
  ln -sf "$ROOT/$d/ffmpeg" tools/bin/ffmpeg
  ln -sf "$ROOT/$d/ffprobe" tools/bin/ffprobe
  rm -f tools/ffmpeg.tar.xz tools/ffmpeg.tar.xz.md5
fi
ffmpeg -hide_banner -version | head -1

step "sources (pinned)"
get_repo hallo fudan-generative-vision/hallo "$HALLO_COMMIT"
[ "$ROLE" = render ] || get_repo MUTE jindl465/MUTE "$MUTE_COMMIT"

step "python 3.10 + venvs"
uv python install 3.10
[ -x envs/hallo/bin/python ] || uv venv -q --python 3.10 --python-preference only-managed envs/hallo
if [ "$ROLE" != render ]; then
  [ -x envs/mute/bin/python ] || uv venv -q --python 3.10 --python-preference only-managed envs/mute
fi

# Pins that no longer exist on PyPI (checked 2026-12-04) are overridden here, nowhere else:
#   mediapipe 0.10.14 was removed from PyPI -> 0.10.15 (next release, same FaceLandmarker task API)
#   huggingface_hub: unpinned in Hallo's requirements, and >=0.26 drops cached_download that
#   diffusers 0.27.2 imports -> 0.23.4, the version MUTE's requirements pin
printf 'mediapipe==0.10.15\nhuggingface_hub==0.23.4\n' > envs/overrides.txt

if [ "$ROLE" != render ]; then
  step "mute env packages"
  uv pip install --python envs/mute/bin/python "${UV_IDX[@]}" \
    --override envs/overrides.txt -r MUTE/requirements.txt
  uv pip freeze --python envs/mute/bin/python > envs/mute.lock.txt
  # Extras, constrained to the lock so they cannot move torch/numpy/etc.:
  #   setuptools: triton (pulled by torch/xformers) imports it; uv venvs do not ship it.
  #   whisper/jiwer/pesq/pystoi: audio metrics (scripts/eval_audio.py), not in the MUTE repo.
  uv pip install --python envs/mute/bin/python -c envs/mute.lock.txt "${UV_IDX[@]}" \
    setuptools==70.0.0 openai-whisper jiwer pesq pystoi
  uv pip freeze --python envs/mute/bin/python > envs/mute.lock.txt
fi

step "hallo env packages (dev-only tools dropped)"
grep -v -E '^(isort|pylint|pre-commit|gradio)==' hallo/requirements.txt > envs/hallo.requirements.txt
uv pip install --python envs/hallo/bin/python "${UV_IDX[@]}" \
  --override envs/overrides.txt -r envs/hallo.requirements.txt
uv pip install --python envs/hallo/bin/python --no-deps -e hallo
uv pip freeze --python envs/hallo/bin/python > envs/hallo.lock.txt

step "Hallo checkpoints -> $ROOT/pretrained_models"
envs/hallo/bin/huggingface-cli download fudan-generative-ai/hallo \
  --local-dir pretrained_models --exclude README.md .gitattributes
if [ -d MUTE ]; then
  for d in stable-diffusion-v1-5 sd-vae-ft-mse face_analysis motion_module hallo wav2vec audio_separator; do
    ln -sfn "$ROOT/pretrained_models/$d" "MUTE/pretrained_models/$d"
  done
fi
if [ -d hallo/pretrained_models ] && [ ! -L hallo/pretrained_models ]; then
  for d in "$ROOT"/pretrained_models/*/; do ln -sfn "${d%/}" "hallo/pretrained_models/$(basename "$d")"; done
else
  ln -sfn "$ROOT/pretrained_models" hallo/pretrained_models
fi

if [ "$ROLE" != render ]; then
  step "SyncNet weights"
  sd=MUTE/eval/syncnet
  [ -s $sd/data/syncnet_v2.model ] || fetch \
    https://www.robots.ox.ac.uk/~vgg/software/lipsync/data/syncnet_v2.model $sd/data/syncnet_v2.model
  [ -s $sd/detectors/s3fd/weights/sfd_face.pth ] || fetch \
    https://www.robots.ox.ac.uk/~vgg/software/lipsync/data/sfd_face.pth $sd/detectors/s3fd/weights/sfd_face.pth
fi

step "sanity"
if [ "$ROLE" != render ]; then
  envs/mute/bin/python -c "import torch,diffusers,transformers,insightface,mediapipe;print('mute torch',torch.__version__,'cuda',torch.cuda.is_available(),torch.cuda.get_device_name(0))"
fi
envs/hallo/bin/python -c "import torch,hallo,decord,audio_separator,insightface;print('hallo torch',torch.__version__,'cuda',torch.cuda.is_available(),torch.cuda.get_device_name(0))"
du -sh pretrained_models envs "$HOME/.cache/uv" 2>/dev/null || true
df -h "$ROOT" | tail -1
step "SETUP DONE"

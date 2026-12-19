# Source this on the GPU host before running anything:  source ~/mute-repro/scripts/env.sh
export ROOT="${ROOT:-$HOME/mute-repro}"
export PATH="$ROOT/tools/bin:$HOME/.local/bin:$PATH"
export MUTE_PY="$ROOT/envs/mute/bin/python"
export HALLO_PY="$ROOT/envs/hallo/bin/python"
export HF_HUB_DISABLE_TELEMETRY=1
export PYTHONNOUSERSITE=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

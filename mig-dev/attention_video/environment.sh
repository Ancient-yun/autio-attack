set -euo pipefail
umask 077
S=/scratch/$USER/mute
K=a86-full-20261214-1117
R="$S/runs/fb-attn-video-0036-0077-20261218-0334"
[ "$(hostname -s)" = gdebug02 ]
cd "$R"
module load apptainer/1.4.5
image=/apps/common/kisti-container/images/pytorch-25.11-py3-ds0.19.9-aarch64.sif
export APPTAINER_CACHEDIR="$S/cache/apptainer" APPTAINER_TMPDIR="$S/cache/tmp"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
container=(apptainer exec --nv --cleanenv --no-home --bind "$S:$S" --pwd "$R"
 --env OMP_NUM_THREADS=2 --env OPENBLAS_NUM_THREADS=2 --env MKL_NUM_THREADS=2 --env TOKENIZERS_PARALLELISM=false
 --env "PYTHONPATH=$S/code/$K/video:$S/env/$K" --env HF_HUB_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1 --env PYTHONDONTWRITEBYTECODE=1
 --env "HF_HOME=$S/cache/hf" --env "TMPDIR=$S/cache/tmp" --env "XDG_CACHE_HOME=$S/cache/xdg"
 --env "CUDA_CACHE_PATH=$S/cache/cuda" --env "USE_PYTORCH_KERNEL_CACHE=0" --env "TZ=Asia/Seoul")

#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
clip=$1
mode=$2
[[ "$clip" =~ ^(0063|0072|0031|0032)$ ]]
[[ "$mode" =~ ^(one|fit|verify)$ ]]
[[ "$(hostname -s)" = jupyter-mute-fb-$clip-* ]]
mkdir -p logs "out/$clip"
exec 9>"out/$clip/run.lock"
flock -n 9 || exit 74
donefile="out/$clip/$mode.ok"
if test -e "$donefile";then echo finished;exit 0;fi
exec >>"logs/$clip-$mode.log" 2>&1
trap 'echo RESULT=$? "$(date -Is)"' EXIT
date -Is
S="$(cd ../.. && pwd)"
K=a86-full-20261214-1117
export FB_DATA="$S/runs/vis-a40-pgd200-20261214-01/data" FB_WEIGHTS="$S/data/$K"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$S/code/$K/video"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$PWD/cache/$clip"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source env/bin/activate
export FB_FFMPEG="$(python -c 'import imageio_ffmpeg;print(imageio_ffmpeg.get_ffmpeg_exe())')"
nvidia-smi -L
python -c 'import json,hashlib,pathlib; assert all(hashlib.sha256(pathlib.Path(k).read_bytes()).hexdigest()==v for k,v in json.load(open("integrity.json")).items())'
if [[ -f out/$clip/C.partial.mp4 && ! -e out/$clip/C.mp4 ]]; then
    "$FB_FFMPEG" -nostdin -v error -xerror -i "out/$clip/C.partial.mp4" -map 0:v:0 -map 0:a:0 -f null -
    python -c 'import sys,subprocess;assert len(subprocess.check_output([sys.argv[1],"-nostdin","-v","error","-xerror","-i",sys.argv[2],"-f","rawvideo","-pix_fmt","rgb24","-"]))==16*512*512*3' "$FB_FFMPEG" "out/$clip/C.partial.mp4"
    mv "out/$clip/C.partial.mp4" "out/$clip/C.mp4"
    echo "Baseline validated and recovered."
fi
timeout --foreground 5400 python -u pilot.py "$clip" "$mode" </dev/null
touch "$donefile"

#!/bin/bash
set -euo pipefail
umask 077
mkdir -p logs prep out cache weights archives pretrained_models/face_analysis/models
prev=../fb-dev8-20261218-0005
for f in env face_env sep_env measure_env harmonic_flow_bridge mute_core.py visualize_lip_attn.py face.task glintr100.onnx scrfd_10g_bnkps.onnx sep_models config.json;do
    test -e "$prev/$f"
    if [ ! -e "$f" ]; then ln -s "$prev/$f" "$f";fi
done
for f in sfd_face.pth syncnet_v2.model; do
    test -f "$prev/weights/$f"
    if [ ! -e "weights/$f" ];then ln -s "$PWD/$prev/weights/$f" "weights/$f";fi
done
if [ ! -e pretrained_models/face_analysis/models/face_landmarker_v2_with_blendshapes.task ];then
    ln -s "$PWD/face.task" pretrained_models/face_analysis/models/face_landmarker_v2_with_blendshapes.task
fi
python3 -B - <<'PY'
from devlib import *
for group in ['input','fit','measure','render']:
    for f,h in read(group+'_hashes.json').items():assert sha(f)==h,f
for k,x in rows.items():
    clean(k)
    assert rows[x['donor']]['eval_png_sha256']==x['donor_png_sha256'] and k!=x['donor']
    assert sha('portraits/'+k+'.png')==x['eval_png_sha256']
print('VERIFIED',len(rows),'clean audio and portraits; 404 blocks per condition')
PY
for script in *.sh;do bash -n "$script";done
touch ready.ok

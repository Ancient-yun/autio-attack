#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
prev=../fb-eval50-pgd50-20261218-0531
mkdir -p logs prep out cache archives
for f in env face_env sep_env measure_env harmonic_flow_bridge face.task sep_models config.json weights syncnet; do
    test -e "$prev/$f"
    if [[ ! -e "$f" ]]; then ln -s "$prev/$f" "$f"; fi
done
for f in *.sh; do bash -n "$f"; done
python3 -B - <<'PY'
from devlib import *
import shutil
prior = ROOT.parent / SPEC['prior']
refs = read('references.json')
assert sha(prior/'protocol.json') == SPEC['prior_protocol_sha256']
assert sha(prior/'clips.csv') == sha('clips.csv')
for key in ['bridge','harmonic']:
    name = 'harmonic_flow_bridge/'+key+'.py'
    assert sha(name) == SPEC['source_sha256']['zip/harmonic-flow-bridge/src/'+name]
assert sha('syncnet/evaluate_syncnet.py') == SPEC['source_sha256']['MUTE/eval/syncnet/evaluate_syncnet.py']
for k, row in rows.items():
    clean(k)
    source = prior/'out'/k
    assert (source/'complete.ok').exists()
    assert read(prior/'archives'/(k+'.json'))['sha256'] == refs[k]['archive']
    assert sha(source/'syncnet.json') == refs[k]['sync_sha']
    assert sha(source/'quality.json') == refs[k]['quality_sha']
    (Path('out')/k).mkdir(exist_ok=True)
    p = Path('prep')/k
    p.mkdir(exist_ok=True)
    for name in ['face.json','face.safetensors','separation.json','vocals.wav']:
        if not (p/name).exists():
            shutil.copyfile(prior/p/name,p/name)
    assert sha(p/'face.safetensors') == read(p/'face.json')['sha'] == refs[k]['face_sha']
    assert sha(p/'vocals.wav') == read(p/'separation.json')['voice'] == refs[k]['vocal']
    assert read(p/'separation.json')['input'] == row['source_wav_sha256']
    for name in ['C.mp4','C-render.json']:
        target = Path('out')/k/name
        if not target.exists():
            shutil.copyfile(source/name,target)
    assert sha(Path('out')/k/'C.mp4') == refs[k]['clean_video']
print('Verified',len(rows),'inputs, clean renders, matching archived controls and bridge hashes')
PY
touch ready.ok

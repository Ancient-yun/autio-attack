"""Export fixed non-diffusion inputs on CPU with the existing Hallo preprocessing tools."""
import os, sys, hashlib, json, shutil, time
from pathlib import Path
import torch, numpy as np, soundfile as sf
from audio_separator.separator import Separator
from hallo.datasets import image_processor as images
from hallo.utils.util import resample_audio
from omegaconf import OmegaConf
from safetensors.torch import save_file

base, out = map(Path,sys.argv[1:3])
clip='0048'
assert not torch.cuda.is_available()
cache=out/'cache'
cache.mkdir(exist_ok=True,parents=True)
audio=base/'results/audio'/f'{clip}_art_a.wav'
portrait=base/'raw/portraits'/f'{clip}.jpg'
meta=json.loads((audio.parent / (clip+'.json')).read_text())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert digest(audio)==meta['sha256']
cfg=OmegaConf.load('configs/inference/default.yaml')
assert cfg.data.n_sample_frames==16 and cfg.inference_steps==40
start=time.perf_counter()
# Force ONNX to use the CPU for the same face preprocessing as the original renderer.
FaceAnalysis=images.FaceAnalysis
def cpu_face(*a,**kw):
    kw['providers']=['CPUExecutionProvider']
    return FaceAnalysis(*a,**kw)
images.FaceAnalysis=cpu_face
ip=images.ImageProcessor((512,512),cfg.face_analysis.model_path)
try:
    pixels,region,emb,*masks=ip.preprocess(str(portrait),str(cache),cfg.face_expand_ratio)
finally:ip.close()
assert np.linalg.norm(emb)>0 and all(len(m)==4 for m in masks)
tensors={'pixels':pixels,'region':region,'face':torch.tensor(emb.reshape(1,-1))}
for i,group in enumerate(masks):
    for j,m in enumerate(group):tensors[f'mask_{i}_{j}']=m
assert all(torch.isfinite(t).all() for t in tensors.values())
save_file({n:t.contiguous() for n,t in tensors.items()},str(out/'face.safetensors'))
print('face ready',pixels.shape,region.shape,round(time.perf_counter()-start,2),flush=True)
sep_path=Path(cfg.audio_separator.model_path)
sep=Separator(output_dir=str(cache),output_single_stem='vocals',model_file_dir=str(sep_path.parent))
sep.load_model(sep_path.name)
assert sep.torch_device.type=='cpu'
vocals=sep.separate(str(audio))
vocal=cache/vocals[0]
resample_audio(str(vocal),str(out/'vocals.wav'),16000)
x,sr=sf.read(out/'vocals.wav')
info=sf.info(audio)
assert sr==info.samplerate==16000 and len(x)>0 and np.isfinite(x).all()
t=time.perf_counter()-start
report=dict(id=clip,condition='art_a',seed=42,frames=(info.frames+639)//640,samples=info.frames,vocal_samples=len(x),
            sec=info.duration,sha256=digest(audio),portrait_sha=digest(portrait),face_sha=digest(out/'face.safetensors'),
            vocal_sha=digest(out/'vocals.wav'),prep_sec=round(t,2),device='CPU')
(out/'input.json').write_text(json.dumps(report,indent=2))
(out/'config.json').write_text(json.dumps(OmegaConf.to_container(cfg,resolve=True),indent=2))
print(report)

"""Re-separate both protected recordings with the same vocal model as the clean window."""
import hashlib, json, sys, subprocess, os, shutil, socket
from pathlib import Path
import numpy as np
from audio_separator.separator import Separator
import soundfile as sf

BASE=Path(__file__).resolve().parent
clip=sys.argv[1]
assert clip in ("0063","0072","0031","0032") and socket.gethostname().startswith("jupyter-mute-fb-"+clip+"-")
orig=BASE.parent.parent/"runs"/"vis-a40-pgd200-20261214-01"/"data"/clip
dest=BASE/"out"/clip
cache=BASE/"cache"/clip/"sep"
cache.mkdir(exist_ok=True,parents=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def wave(p):
    y,s=sf.read(p,always_2d=True)
    assert s==16000 and y.shape[0]==10240 and np.isfinite(y).all() and y.std()>1e-4
    return y.mean(axis=1)
model=BASE/"sep_models"/"Kim_Vocal_2.onnx"
assert sha(model)=="ce74ef3b6a6024ce44211a07be9cf8bc6d87728cc852a68ab34eb8e58cde9c8b"
sep=Separator(output_dir=str(cache),output_single_stem="vocals",model_file_dir=str(model.parent))
sep.load_model(model.name)
assert sep.torch_device.type=="cpu"
ref=wave(orig/"vocals.wav")
clean=wave(orig/"clean.wav")
scores={}
for arm in (["C"] if "check" in sys.argv else ["C","M","H"]):
    source=orig/"clean.wav" if arm=="C" else dest/arm/"020.wav"
    output=dest/"clean_check.wav" if arm=="C" else dest/arm/"vocals.wav"
    inp=cache/(arm+"_source.wav")
    shutil.copyfile(source,inp)
    vocal=cache/sep.separate(str(inp))[0]
    subprocess.run(["ffmpeg","-nostdin","-v","error","-y","-i",str(vocal),"-ar","16000",str(output)],check=True)
    v=wave(output)
    scores[arm]=dict(source=sha(source),vocal=sha(output),vocal_delta_rms=float(np.sqrt(np.mean((v-ref)**2))),correlation=float(np.corrcoef(ref,v)[0,1]),linf=float(np.abs(wave(source)-clean).max()))
    print(arm,scores[arm],flush=True)
    assert scores[arm]["linf"]<=.004
    if arm=="C":assert scores["C"]["correlation"]>.999
(dest/"separation.json").write_text(json.dumps(scores,indent=2,allow_nan=False))

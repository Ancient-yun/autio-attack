"""Audit the three rendered videos and final waveforms."""
from pathlib import Path
import hashlib,json,subprocess,sys
import numpy as np
import soundfile as sf
import imageio_ffmpeg
key=sys.argv[1]
folder=Path("out")/key
x=Path("../../runs/vis-a40-pgd200-20261214-01/data")/key/"clean.wav"
def wave(path):
    arr,sr=sf.read(path)
    assert sr==16000 and arr.shape==(10240,) and np.isfinite(arr).all()
    return arr
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
ref=wave(x)
audit={}
for arm in ("C","M","H"):
    path=x if arm=="C" else folder/arm/"020.wav"
    video=folder/(arm+".mp4")
    d=wave(path)-ref
    assert np.max(np.abs(d))<=.004
    raw=subprocess.check_output([imageio_ffmpeg.get_ffmpeg_exe(),"-v","error","-xerror","-i",str(video),"-f","rawvideo","-pix_fmt","rgb24","-"])
    assert len(raw)==16*512*512*3
    audit[arm]=dict(video=sha(video),audio=sha(path),frames=16,linf=float(np.max(np.abs(d))),
                    snr=None if arm=="C" else float(10*np.log10(np.mean(ref**2)/np.mean(d**2))))
(folder/"audit.json").write_text(json.dumps(audit,indent=2,allow_nan=False))

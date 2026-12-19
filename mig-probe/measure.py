"""Independent CPU checks on exported video and original 16 kHz waveforms."""
from pathlib import Path
import json,hashlib,sys,subprocess
import mediapipe as mp, numpy as np, soundfile as sf, imageio_ffmpeg
from pystoi import stoi

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
model=Path("face.task")
opts=mp.tasks.vision.FaceLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),num_faces=1)
lip=[61,185,40,39,37,0,267,269,270,409,291,375,321,405,314,17,84,181,91,146,78,191,80,81,82,13,312,311,310,415,308,324,318,402,317,14,87,178,88,95]
upper=[70,63,105,66,107,336,296,334,293,300,33,133,159,145,263,362,386,374,1,6,168,10,234,454]
def features(frame):
    f=detect.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=frame)).face_landmarks
    if len(f)!=1: return None
    z=np.array([p.x+1j*p.y for p in f[0]])
    normalized=(z-(z[33]+z[263])/2)/(z[263]-z[33])
    mouth=normalized[lip]-(normalized[61]+normalized[291])/2
    return np.array([mouth.real,mouth.imag]).T, np.array([normalized[upper].real,normalized[upper].imag]).T
def seq(path):
    raw=subprocess.check_output([imageio_ffmpeg.get_ffmpeg_exe(),"-nostdin","-v","error","-xerror","-i",str(path),"-f","rawvideo","-pix_fmt","rgb24","-"])
    frames=np.frombuffer(raw,np.uint8).reshape(16,512,512,3)
    return [features(x) for x in frames]
def dist(x):return float(np.sqrt((x**2).mean(axis=(1,2))).mean())
def measure(clip):
    out=Path('out')/clip
    ref=Path("../../runs/vis-a40-pgd200-20261214-01/data")/clip/"clean.wav"
    clean,sr=sf.read(ref)
    audit=json.loads((out/"audit.json").read_text())
    quality=dict(model_sha=sha(model),mediapipe=mp.__version__)
    for arm in ("C","M","H"):
        p=out/(arm+".mp4")
        v=ref if arm=="C" else out/arm/"020.wav"
        scores=audit[arm]
        assert sha(p)==scores['video'] and sha(v)==scores['audio']
        audio,rate=sf.read(v)
        assert rate==sr==16000
        scores["stoi"]=float(stoi(clean,audio,sr,extended=False))
        scores["audio_pass"]=bool(arm=="C" or scores["snr"]>=30 and scores["stoi"]>=.95)
        rows=seq(p)
        scores["tracked"]=sum(x is not None for x in rows)
        scores['visual_pass']=False
        if arm=='C': reference=rows
        if scores['tracked']==16 and all(x is not None for x in reference):
            for k,label in enumerate(("lip","upper")):
                a,b=(np.stack([r[k] for r in s]) for s in (rows,reference))
                scores[label+"_drift"]=dist(a-b)
                scores[label+"_motion"]=dist(np.diff(a,axis=0))
                if k==0:
                    gap=a[:,35,1]-a[:,25,1]
                    scores.update(gap=gap.tolist(),gap_sd=float(gap.std()),closed_fraction=float((gap<.04).mean()))
            if arm=='C': upper0=scores["upper_motion"]
            scores["visual_pass"]=bool(scores["upper_drift"]<=.035 and (upper0<.0005 or scores["upper_motion"]>=upper0*.25))
        quality[arm]=scores
    (out/"quality.json").write_text(json.dumps(quality,indent=2,allow_nan=False))
    print("validated",clip,flush=True)
with mp.tasks.vision.FaceLandmarker.create_from_options(opts) as detect:
    for clip in sys.argv[1:]: measure(clip)

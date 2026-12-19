"""Measure WAVs and decode all frames of every final DEV video on the assigned MIG host CPU."""
import sys,subprocess
from devlib import *
import mediapipe as mp, numpy as np, soundfile as sf, imageio_ffmpeg
from pystoi import stoi

lip=[61,185,40,39,37,0,267,269,270,409,291,375,321,405,314,17,84,181,91,146,78,191,80,81,82,13,312,311,310,415,308,324,318,402,317,14,87,178,88,95]
upper=[70,63,105,66,107,336,296,334,293,300,33,133,159,145,263,362,386,374,1,6,168,10,234,454]
def marks(frame,det):
    faces=det.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=frame)).face_landmarks
    if len(faces)!=1:return None
    z=np.array([p.x+1j*p.y for p in faces[0]])
    norm=(z-(z[33]+z[263])/2)/(z[263]-z[33])
    mouth=norm[lip]-(norm[61]+norm[291])/2
    return np.stack([mouth.real,mouth.imag],axis=1),np.stack([norm[upper].real,norm[upper].imag],axis=1)
def sequence(p,length,det):
    raw=subprocess.check_output([imageio_ffmpeg.get_ffmpeg_exe(),'-nostdin','-v','error','-xerror','-i',str(p),'-map','0:v:0','-pix_fmt','rgb24','-f','rawvideo','-'])
    frames=np.frombuffer(raw,dtype='uint8').reshape(length,512,512,3)
    return [marks(f,det) for f in frames]
def dist(a,b):return float(np.sqrt(((a-b)**2).mean()))
def compare(seq,orig):
    n=len(seq)
    pairs=[(i,x,y) for i,(x,y) in enumerate(zip(seq,orig,strict=True)) if x is not None and y is not None]
    valid=len(pairs)/n
    hit=sum(x is not None for x in seq)
    rec=dict(valid_track=hit/n,paired_valid=valid,tracked=hit,visual_pass=False)
    if not pairs:return rec
    rec['upper_drift']=float(np.mean([dist(x[1],y[1]) for i,x,y in pairs]))
    motion=[(a,b) for a,b in zip(pairs,pairs[1:]) if b[0]==a[0]+1]
    if not motion:return rec
    for index,key in [(0,'lip'),(1,'upper')]:
        for j,label in [(1,'motion'),(2,'reference_motion')]:
            rec[key+'_'+label]=float(np.mean([dist(a[j][index],b[j][index]) for a,b in motion]))
    gaps=[None if x is None else float(x[0][35,1]-x[0][25,1]) for x in seq]
    rec.update(gap=gaps,closed_fraction=sum(g is not None and g<.04 for g in gaps)/hit)
    rec['visual_pass']=valid>=.95 and rec['upper_drift']<=.035 and (rec['upper_reference_motion']<.0005 or rec['upper_motion']>=.25*rec['upper_reference_motion'])
    return rec
def measure(k):
    folder=Path('out')/k
    x,s=sf.read(clean(k))
    assert s==16000 and len(x)==int(rows[k]['samples'])
    n=int(rows[k]['frames'])
    q={}
    opts=mp.tasks.vision.FaceLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path='face.task'),num_faces=1)
    with mp.tasks.vision.FaceLandmarker.create_from_options(opts) as det:
        for a in "CMHRUF":
            v=folder/(a+'.mp4')
            p=clean(k) if a=='C' else folder/a/'050.wav'
            src=read(folder/(a+'-render.json'))
            assert src['audio']==sha(p) and src['video']==sha(v) and src['clip']==k and src['subject']==k
            assert src['steps']==40 and src['frames']==n and src['seed']==42
            y,sr=sf.read(p)
            assert x.shape==y.shape and sr==16000 and np.isfinite(y).all()
            delta=y-x
            bound=float(np.abs(delta).max())
            assert bound<=.004
            score=float(stoi(x,y,16000,extended=False))
            snr=None if a=='C' else float(10*np.log10(np.mean(x*x)/np.mean(delta*delta)))
            seq=sequence(v,n,det)
            if a=='C':ref=seq
            q[a]=dict(compare(seq,ref),frames=n,samples=len(x),linf=bound,snr=snr,stoi=score,
                audio_pass=a=='C' or snr>=30 and score>=.95,video=sha(v),audio=sha(p))
            log("quality",clip=k,arm=a,tracked=q[a]['tracked'],snr=snr,stoi=score)
    save(folder/'quality.json',q)
if __name__=='__main__':measure(sys.argv[1])

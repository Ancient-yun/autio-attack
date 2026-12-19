"""Audit the diagnostic, using all spatial cells and valid frames. No inference runs here."""
import json, hashlib, csv, sys
from pathlib import Path
import numpy as np
import cv2
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from experiment_paths import FLOW
D=FLOW/'fb-dev8-20261218-0005/attention-full-video'
R=D.parent
CLIPS={'0036':68,'0077':74}
ARMS='CMH'
PAIRS=['CM','CH','MH']
PATHS=['full','face','lip']
def read(p):return json.loads(p.read_text(encoding='utf8'))
def save(p,o):p.write_text(json.dumps(o,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def arrays(k):return dict(np.load(D/(k+'.npz'),allow_pickle=False))
def frames(k,a):
    video=R/'out'/k/(a+'.mp4')
    cap=cv2.VideoCapture(str(video))
    assert cap.isOpened() and cap.get(cv2.CAP_PROP_FPS)==25
    try:
        for j in range(CLIPS[k]):
            ok,im=cap.read()
            assert ok and im.shape==(512,512,3)
            yield im
        assert not cap.read()[0]
    finally:cap.release()
def regions(x):
    # Only used for secondary summaries, never for restricting the maps.
    mouth=x['mask_lip']>=.5
    outside=(x['mask_full']>=.5)&~mouth
    return {'outside':outside,'face':~(outside|mouth),'mouth':mouth}
def per_region(x,r):
    return {n:float(x[...,m].mean()) for n,m in r.items()}
def audit(k):
    x=arrays(k)
    meta=read(D/(k+'.json'))
    folder=R/'out'/k
    assert meta['run']==R.name and meta['clip']==k and meta['npz_sha']==sha(D/(k+'.npz'))
    assert len(meta['layers'])==16 and meta['selected']==[8,16,24,32] and len(meta['schedule'])==40
    blocks=meta['blocks']
    assert [(t['start'],t['valid']) for t in blocks]==[(i,min(16,CLIPS[k]-i)) for i in range(0,CLIPS[k],16)]
    assert all(t['checks']==64*4*3 and t['code']==sha(Path(__file__).with_name('capture.py')) for t in blocks)
    assert len(x)==24
    for name,a in x.items():
        assert a.shape==((64,64) if name.startswith('mask_') else (CLIPS[k],64,64))
        assert np.isfinite(a).all() and a.min()>=0
    sync=read(folder/'syncnet.json')['original']
    r=regions(x)
    assert r['mouth'].sum()==meta['face']['lip_count']
    stats={'clip':k,'frames':CLIPS[k],'checks':sum(b['checks'] for b in blocks),
           'max_l2':max(b['relative_l2_max'] for b in blocks),'max_sum_error':max(b['sum_error_max'] for b in blocks),
           'area':{n:float(z.mean()) for n,z in r.items()},'arms':{},'pairs':{}}
    rows=[]
    for arm in ARMS:
        record=meta['arms'][arm]
        assert sha(folder/(arm+'.mp4'))==record['video']==sync[arm]['video']
        assert sha(folder/('clean.wav' if arm=='C' else arm+'/050.wav'))==record['audio']
        assert sync[arm]['audio']==meta['arms']['C']['audio']
        assert record['frames']==CLIPS[k]
        z=x[arm+'_visual']
        assert abs(z.mean((1,2))-1).max()<1e-4
        top=z.reshape(len(z),-1).argmax(1)
        y0,x0=np.unravel_index(z.mean(0).argmax(),(64,64))
        stats['arms'][arm]=dict(sync=sync[arm]['confidence'],
            visual=per_region(z,r),peaks={n:int(mask.flatten()[top].sum()) for n,mask in r.items()},
            peak_xy=[int(x0),int(y0)],mean_replay_error=sum(b['valid']*b['errors'][arm]['mae'] for b in blocks)/CLIPS[k],
            audio_peak={name:float(x[arm+'_'+name].mean()) for name in PATHS})
        for f in range(CLIPS[k]):
            rows.append([k,f,f/25,arm,'received',float(z[f].mean()),*per_region(z[f],r).values()])
    for pair in PAIRS:
        a,b=pair
        delta=x[b+'_visual']-x[a+'_visual']
        absdiff=np.abs(delta)
        tv=absdiff.mean((1,2))/2
        stats['pairs'][pair]=dict(visual_tv=float(tv.mean()),tv=tv.tolist(),peak_frame=int(tv.argmax()),
                   lip_window=float(x[pair+'_lip'][16:32,r['mouth']].mean()),
                   visual_mae=per_region(absdiff,r),visual_bias=per_region(delta,r),
                   audio_js={t:dict(total=float(x[pair+'_'+t].mean()),**per_region(x[pair+'_'+t],r)) for t in PATHS})
        for f in range(CLIPS[k]):
            rows.append([k,f,f/25,pair,'visual_abs_delta',float(absdiff[f].mean()),*per_region(absdiff[f],r).values()])
            for name in PATHS:
                j=x[pair+'_'+name][f]
                rows.append([k,f,f/25,pair,name+'_js',float(j.mean()),*per_region(j,r).values()])
    with (D/(k+'-frames.csv')).open('w',newline='',encoding='utf-8-sig') as stream:
        w=csv.writer(stream)
        w.writerow(['clip','frame0','seconds','arm_or_pair','metric','all','outside','face_without_mouth','mouth_region'])
        w.writerows(rows)
    save(D/(k+'-metrics.json'),stats)
    for tag,group in [('visual',ARMS)]+[(n,ARMS) for n in PATHS]:
        data=np.stack([x[a+'_'+tag] for a in group])
        print(k,tag,np.quantile(data,[.005,.5,.995]).round(5))
    for a,s in stats['arms'].items():print(k,a,s['peaks'],s['peak_xy'],np.round(list(s['visual'].values()),3),s['mean_replay_error'])
    for p,s in stats['pairs'].items():print(k,p,round(s['visual_tv']*100,4),s['peak_frame'],np.round(list(s['visual_mae'].values()),4),[round(t['total'],5) for t in s['audio_js'].values()])
    return stats
if __name__=='__main__':
    for k in sys.argv[1:] or CLIPS:audit(k)

"""Combine DEV outputs & full-screen replay data, without running the generator."""
from pathlib import Path
import csv, json, hashlib, os, math, sys, io, itertools
import cv2
import numpy as np
import soundfile as sf
from scipy.stats import rankdata, binomtest, spearmanr
from functools import lru_cache
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
from experiment_paths import FLOW
R=Path(os.environ.get('FB_RUN',FLOW/'fb-dev8-20261218-0005'))
OUT=R/'attention-dev8'
OLD=R/'attention-full-video'
TOOLS=HERE.parent/'attention_video'
for path in [OUT, OUT/'data', OUT/'media', OUT/'source', OUT/'build']:
    path.mkdir(exist_ok=True,parents=True)
def read(p):
    return Path(p).read_text(encoding='utf-8-sig')
def load(p):
    return json.loads(read(p))
def save(p,v):
    Path(p).write_text(json.dumps(v,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf-8')
def sha(p):
    with open(p,'rb') as f:
        h=hashlib.sha256()
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
        return h.hexdigest()
def writecsv(name,rows):
    with open(OUT/'data'/name,'w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
HEALTH=load(R/'health.json')
CLIPS=tuple(sorted(HEALTH['clips']))
ALL='CMHRUF'
MAIN='CMH'
PAIRS=('CM','CH','MH')
PATHS=('full','face','lip')
REGIONS=('mouth','face','outside')
N={k:load(R/'out'/k/'fit-config.json')['frames'] for k in CLIPS}
cv2.setNumThreads(2)
def folder(k):
    return OLD if k in ('0036','0077') else OUT
def source(k):
    return TOOLS/'capture.py' if folder(k)==OLD else OUT/'source'/'capture.py'
def trace(k):
    return folder(k)/(k+'.npz')
def maps(k):
    with np.load(trace(k),allow_pickle=False) as a:return dict(a)
def masks(x):
    mouth=x['mask_lip']>=.5
    outside=(x['mask_full']>=.5)&~mouth
    zones=dict(mouth=mouth,face=~(mouth|outside),outside=outside)
    assert all(m.any() for m in zones.values()) and np.all(sum(m.astype(int) for m in zones.values())==1)
    return zones
def decode(k,a):
    v=cv2.VideoCapture(str(R/'out'/k/(a+'.mp4')))
    assert v.isOpened() and v.get(cv2.CAP_PROP_FPS)==25
    try:
        for j in range(N[k]):
            ok,img=v.read()
            assert ok and img.shape==(512,512,3),(k,a,j)
            yield img
        assert not v.read()[0]
    finally:v.release()
def mean(seq):
    return float(np.mean(list(seq),dtype='float64'))
def db(x):
    return float(10*np.log10(np.mean(np.square(x))))
def table(k):
    d=R/'out'/k
    sy=load(d/'syncnet.json')
    q=load(d/'quality.json')
    fit=load(d/'fit-config.json')
    assert fit['clip']==k and fit['updates']==50 and fit['seed']==42 and fit['steps']==40 and fit['alpha']==.0002 and fit['epsilon']==.004
    c,sr=sf.read(d/'clean.wav')
    rows={}
    for a in ALL:
        orig=sy['original'][a]
        aux=sy['matching'][a]
        r=load(d/(a+'-render.json'))
        b=q[a]
        wav=d/'clean.wav' if a=='C' else d/a/'050.wav'
        assert sha(wav)==r['audio']==b['audio']==aux['audio'] and orig['audio']==q['C']['audio']
        assert sha(d/(a+'.mp4'))==b['video']==r['video']==orig['video']==aux['video']
        assert r['seed']==42 and r['steps']==40 and r['frames']==N[k]==b['frames']
        v,rate=sf.read(wav)
        assert rate==sr==16000 and len(c)==len(v)==b['samples'] and len(b['gap'])==N[k]
        if a!='C':
            assert load(d/a/'result.json')['completed']==50
            assert abs(db(c)-db(v-c)-b['snr'])<1e-5 and np.max(np.abs(v-c))<=.004
            assert b['audio_pass']==(b['snr']>=30 and b['stoi']>=.95)
        assert all(math.isfinite(x['confidence']) for x in (orig,aux))
        assert b['visual_pass']==(b['paired_valid']>=.95 and b['upper_drift']<=.035 and (b['upper_reference_motion']<.0005 or b['upper_motion']>=.25*b['upper_reference_motion']))
        rows[a]=dict(clip=k,arm=a,frames=N[k],seconds=N[k]/25,sync=orig['confidence'],offset=orig['offset'],
            matching=aux['confidence'],matching_offset=aux['offset'],snr=b['snr'],stoi=b['stoi'],linf=b['linf'],
            clean_db=db(c),noise_db=None if a=='C' else db(v-c),audio=b['audio_pass'],visual=b['visual_pass'],
            passed=b['audio_pass'] and b['visual_pass'],paired_valid=b['paired_valid'],upper_drift=b['upper_drift'],
            lip_motion=b['lip_motion'],lip_ratio=b['lip_motion']/q['C']['lip_motion'],closed_fraction=b['closed_fraction'],
            upper_motion=b['upper_motion'],upper_ratio=b['upper_motion']/q['C']['upper_motion'],
            video_sha=b['video'],audio_sha=b['audio'])
    assert abs(rows['M']['sync']-rows['H']['sync']-HEALTH['clips'][k]['gain'])<1e-8
    return rows
def check_trace(k,x):
    info=load(folder(k)/(k+'.json'))
    assert info['clip']==k and info['run']==R.name and info['npz_sha']==sha(trace(k))
    assert info['face']==load(R/'prep'/k/'face.json')
    assert info['seed']==42 and len(info['layers'])==16 and len(info['schedule'])==40 and info['selected']==[8,16,24,32]
    assert set(info['arms'])==set(MAIN)
    for a in MAIN:
        rec=load(R/'out'/k/(a+'-render.json'))
        assert all(rec[name]==val for name,val in info['arms'][a].items())
    blocks=info['blocks']
    assert [(b['start'],b['valid']) for b in blocks]==[(j,min(16,N[k]-j)) for j in range(0,N[k],16)]
    for b in blocks:
        assert b['code']==sha(source(k)) and b['schedule']==info['schedule'] and b['checks']==3*16*4*4
        assert b['relative_l2_max']<.015 and b['sum_error_max']<1e-5
    assert len(x)==24 and int(masks(x)['mouth'].sum())==info['face']['lip_count']
    for name,v in x.items():
        assert v.shape==((64,64) if name.startswith('mask_') else (N[k],64,64))
        assert np.isfinite(v).all() and v.min()>=0
        if name.endswith('visual'):assert np.max(np.abs(v.mean((1,2))-1))<1e-5
        elif not name.startswith('mask_'):assert v.max()<=1+1e-6
    return dict(npz_sha=info['npz_sha'],checks=sum(b['checks'] for b in blocks),
        l2=max(b['relative_l2_max'] for b in blocks),mass_error=max(b['sum_error_max'] for b in blocks),
        mae={a:sum(b['valid']*b['errors'][a]['mae'] for b in blocks)/N[k] for a in MAIN})
def per_region(z,m):
    return {r:float(z[:,a].mean(dtype=np.float64)) for r,a in m.items()}
def describe(k,x):
    qa=check_trace(k,x)
    m=masks(x)
    stats=dict(clip=k,frames=N[k],qa=qa,area={r:float(a.mean()) for r,a in m.items()},arms={},pairs={})
    rows=[dict(clip=k,frame0=i,frame1=i+1,seconds=i/25) for i in range(N[k])]
    def col(name,vals):
        assert len(vals)==len(rows)
        for row,v in zip(rows,vals):row[name]=v.item() if isinstance(v,np.generic) else v
    for a in MAIN:
        z=x[a+'_visual'].astype(np.float64)
        top=np.argmax(z.reshape(N[k],-1),axis=1)
        yy,xx=np.unravel_index(top,(64,64))
        names=np.array([next(r for r,zone in m.items() if zone[y,t]) for y,t in zip(yy,xx)])
        col(a+'_peak_x',xx)
        col(a+'_peak_y',yy)
        col(a+'_peak_region',names)
        col(a+'_peak_value',z[np.arange(N[k]),yy,xx])
        mass={}
        for r,zone in m.items():
            col(a+'_density_'+r,z[:,zone].mean(1))
            mass[r]=float((z[:,zone].sum(1)/z.sum((1,2))).mean())
        stats['arms'][a]=dict(density=per_region(z,m),mass=mass,
            peaks={r:int((names==r).sum()) for r in m},
            concentration={p:float(x[a+'_'+p].mean(dtype=np.float64)) for p in PATHS})
        assert abs(sum(mass.values())-1)<1e-6
        for p in PATHS:col(a+'_max_token_'+p,x[a+'_'+p].mean((1,2),dtype=np.float64))
    for pair in PAIRS:
        a,b=pair
        def norm(x):return x/x.sum((1,2),keepdims=True)
        delta=norm(x[b+'_visual'].astype(float))-norm(x[a+'_visual'].astype(float))
        tv=np.abs(delta).sum((1,2))/2
        col(pair+'_tv',tv)
        stats['pairs'][pair]=dict(tv=mean(tv),peak=int(tv.argmax()),tv_frames=tv.tolist(),
            change_share={r:float(np.abs(delta[:,zone]).sum()/np.abs(delta).sum()) for r,zone in m.items()},
            js={})
        for p in PATHS:
            z=x[pair+'_'+p].astype(float)
            col(pair+'_js_'+p,z.mean((1,2)))
            for r,zone in m.items():col(pair+'_js_'+p+'_'+r,z[:,zone].mean(1))
            stats['pairs'][pair]['js'][p]=dict(all=float(z.mean()),**per_region(z,m))
    gaps=load(R/'out'/k/'quality.json')
    opening={a:np.maximum(np.array(gaps[a]['gap'],dtype=float),0) for a in MAIN}
    for a in MAIN:
        assert np.isfinite(opening[a]).all() and len(opening[a])==N[k]
        col(a+'_opening',opening[a])
    stats['timeline']={}
    pixel=rgbdata(k)
    for j,p in enumerate(PAIRS):
        a,b=p
        gap=np.abs(opening[a]-opening[b])
        tv=stats['pairs'][p]['tv_frames']
        js=np.array([row[p+'_js_lip_mouth'] for row in rows])
        q=pixel[:,j].mean((1,2),dtype=np.float64)
        col(p+'_gap_abs',gap)
        col(p+'_pixel_abs',q)
        stats['timeline'][p]=dict(tv=tv,js=js.tolist(),gap=gap.tolist(),rgb=q.tolist(),gap_mae=mean(gap),
            tv_gap_rho=float(spearmanr(tv,gap)[0]),js_gap_rho=float(spearmanr(js,gap)[0]),
            open_rho=float(spearmanr(opening[a],opening[b])[0]))
    writecsv(k+'-frames.csv',rows)
    save(OUT/'data'/(k+'-attention.json'),stats)
    return stats,rows
def pixels(k):
    # A separate, descriptive check on *decoded* MP4s, including all ablations.
    # Never used as a proxy for any attention weights.
    rows=[]; series=[]
    for i,imgs in enumerate(zip(*(decode(k,a) for a in ALL),strict=True)):
        z=dict(zip(ALL,imgs))
        row=dict(clip=k,frame0=i,seconds=i/25)
        reduced=[]
        for a,b in ['CM','CH','MH','CR','CU','CF']:
            diff=cv2.absdiff(z[a],z[b]).mean(axis=2,dtype=np.float32)/255
            row[a+b+'_rgb_mae']=float(diff.mean())
            reduced.append(cv2.resize(diff,(64,64),interpolation=cv2.INTER_AREA))
        series.append(np.stack(reduced))
        rows.append(row)
    assert len(rows)==N[k]
    np.savez_compressed(OUT/'build'/(k+'-pixels.npz'),d=np.stack(series))
    writecsv(k+'-pixels.csv',rows)
    return rows
def rgbdata(k):
    return np.load(OUT/'build'/(k+'-pixels.npz'),allow_pickle=False)['d']
def core():
    assert HEALTH['all_done'] and HEALTH['updates']==2000 and HEALTH['videos']==48
    assert set(HEALTH['verified'])==set(CLIPS) and len(CLIPS)==8
    data={k:table(k) for k in CLIPS}
    pp=[]
    for k in CLIPS:
        if not (OUT/'build'/(k+'-pixels.npz')).exists():pixels(k)
        with (OUT/'data'/(k+'-pixels.csv')).open(encoding='utf-8-sig') as f:
            ps=list(csv.DictReader(f))
        assert len(ps)==N[k]
        pp.extend(ps)
        for a in ALL:
            data[k][a]['rgb_mae']=mean(float(row['C'+a+'_rgb_mae']) for row in ps) if a!='C' else 0
        print('Verified six movies',k,N[k],flush=True)
    writecsv('all-video-frames.csv',pp)
    writecsv('outcomes.csv',[d[a] for d in data.values() for a in ALL])
    save(OUT/'data'/'outcomes.json',data)
    return data
@lru_cache(maxsize=1)
def index_perms(n):
    return np.array(list(itertools.permutations(range(n))),dtype=np.int16)
def rho(a,b):
    u,v=rankdata(a),rankdata(b)
    u-=u.mean(); v-=v.mean()
    value=u@v
    p=float(np.mean(np.abs(u[index_perms(len(a))]@v)>=abs(value)-1e-9))
    return dict(rho=float(value/(np.linalg.norm(u)*np.linalg.norm(v))),p=p)
def inference(scores,att):
    rows=[]
    for k in CLIPS:
        s=scores[k]; t=att[k]; u=t['arms']; q=t['pairs']
        row=dict(clip=k,frames=N[k],gain=s['M']['sync']-s['H']['sync'],
            aux_gain=s['M']['matching']-s['H']['matching'],passed=s['H']['passed'],
            snr=s['H']['snr'],stoi=s['H']['stoi'],clean_db=s['H']['clean_db'],noise_db=s['H']['noise_db'],
            lip_ratio=s['H']['lip_ratio'],rgb_margin=s['H']['rgb_mae']-s['M']['rgb_mae'])
        for r in REGIONS:
            row[r+'_fraction']=t['area'][r]
            for a in MAIN:
                for field in ['density','mass','peaks']:
                    row[a+'_'+r+'_'+field]=u[a][field][r]
            row['CH_share_'+r]=q['CH']['change_share'][r]
        for pair in PAIRS:
            row[pair+'_tv']=q[pair]['tv']
            for p in PATHS:
                for r,j in q[pair]['js'][p].items():row[pair+'_js_'+p+'_'+r]=j
        for pair in PAIRS:
            for measure in ('gap_mae','tv_gap_rho','js_gap_rho','open_rho'):
                row[pair+'_'+measure]=t['timeline'][pair][measure]
        row['tv_margin']=row['CH_tv']-row['CM_tv']
        row['lip_js_margin']=row['CH_js_lip_mouth']-row['CM_js_lip_mouth']
        row['lip_density_margin']=row['H_mouth_density']-row['M_mouth_density']
        rows.append(row)
    writecsv('clips.csv',rows)
    g=np.array([z['gain'] for z in rows])
    null=np.array(list(itertools.product((-1,1),repeat=len(g))))@g
    tests=dict(sign_p=float(binomtest(int((g>0).sum()),len(g)).pvalue),
        signflip_p=float(np.mean(abs(null)>=abs(g.sum())-1e-9)),mean=mean(g),median=float(np.median(g)),
        loo=[float(np.delete(g,i).mean()) for i in range(len(g))],
        associations={z:rho(g,[r[z] for r in rows]) for z in ('tv_margin','lip_js_margin','lip_density_margin','rgb_margin')})
    save(OUT/'data'/'tests.json',tests)
    return rows,tests
if __name__=='__main__':
    if 'core' in sys.argv:core()
    for k in sys.argv[1:]:
        if k in CLIPS:
            z,_=describe(k,maps(k))
            print(k,z['qa'])

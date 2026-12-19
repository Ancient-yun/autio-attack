"""Reduce the two diagnostic captures and match their audio + output identities to DEV8."""
from pathlib import Path
import hashlib, json, csv
import numpy as np
import cv2
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from experiment_paths import FLOW
D=FLOW/'fb-dev8-20261218-0005/attention-0036-0077'
CLIPS=['0036','0077']
ARMS='CMH'
PAIRS=['CM','CH','MH']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf8'))
def arr(k):return dict(np.load(D/(k+'.npz'),allow_pickle=False))
def stats(k,cache):
    meta=read(D/(k+'.json'))
    assert sha(D/(k+'.npz'))==meta['npz_sha']
    m=cache['mask']
    n=int(m.sum())
    assert n==meta['face']['lip_count'] and m.dtype==np.bool_
    assert set(cache)=={'mask'}|{p+'_'+q+s for p in ARMS for q in ['peak','entropy','branch'] for s in ['','_regions']}|{p+'_js'+s for p in PAIRS for s in ['','_regions']}
    src=D.parent/'out'/k
    q=read(src/'quality.json')
    sn=read(src/'syncnet.json')['original']
    out={'clip':k,'area':n/4096,'checks':meta['checks'],'maxerr':meta['relative_l2_max'],'arms':{},'pairs':{}}
    for key,field in cache.items():
        if key=='mask' or key.endswith('_regions'):continue
        assert field.shape==(4,16,64,64) and np.isfinite(field).all() and field.min()>=0
        if not key.endswith('_branch'):assert field.max()<=1.0001
        regional=cache[key+'_regions']
        for reg,idx in [(m,0),(~m,1)]:
            np.testing.assert_allclose(field[:,:,reg].mean(2),regional[:,:,:,idx].mean(1),atol=2e-5)
    for a in ARMS:
        data=meta['arms'][a]
        assert sha(src/(a+'.mp4'))==data['video']==q[a]['video']==sn[a]['video']
        assert sha(src/('clean.wav' if a=='C' else a+'/050.wav'))==data['audio']==q[a]['audio']
        assert sn[a]['audio']==q['C']['audio']
        assert data['frames']==q[a]['frames']
        p=cache[a+'_peak'].astype('float64')
        pm=p.mean((0,1))
        gap=np.array(q[a]['gap'][16:32],dtype=float)
        assert np.isfinite(gap).all()
        out['arms'][a]=dict(sync=sn[a]['confidence'],lip_peak=pm[m].mean(),outside_peak=pm[~m].mean(),
            lip_share=pm[m].sum()/pm.sum(),enrichment=pm[m].mean()/pm[~m].mean(),
            entropy=cache[a+'_entropy'][:,:,m].mean().item(),branch=cache[a+'_branch'][:,:,m].mean().item(),
            temporal_sd=p[:,:,m].mean(2).std(1).mean(),gap=gap.mean(),gap_std=gap.std(),gap_delta=np.abs(np.diff(gap)).mean(),
            coverage=float(q[a]['paired_valid']),lip_motion=q[a]['lip_motion'],mae=data['mae'],rmse=data['rmse'])
        v=cv2.VideoCapture(str(src/(a+'.mp4')))
        assert int(v.get(cv2.CAP_PROP_FRAME_COUNT))==data['frames']
        v.set(cv2.CAP_PROP_POS_FRAMES,23)
        ok,frame=v.read(); v.release()
        assert ok and frame.shape==(512,512,3)
        assert cv2.imwrite(str(D/f'{k}-{a}-frame23.png'),frame)
    for pair in PAIRS:
        a,b=pair
        js=cache[pair+'_js'].astype('float64')
        delta=cache[b+'_peak']-cache[a+'_peak']
        avg=js.mean((0,1))
        iy,ix=map(int,np.unravel_index(avg.argmax(),avg.shape))
        out['pairs'][pair]=dict(js_lip=avg[m].mean(),js_else=avg[~m].mean(),ratio=avg[m].mean()/avg[~m].mean(),
           js_all=avg.mean(),lip_by_step=js[:,:,m].mean((1,2)).tolist(),outside_by_step=js[:,:,~m].mean((1,2)).tolist(),
           lip_by_frame=js[:,:,m].mean((0,2)).tolist(),peak_diff=float(delta[:,:,m].mean()),
           diff_frames=int((delta[:,:,m].mean((0,2))>0).sum()),peak_xy=[ix,iy],peak_inside=bool(m[iy,ix]))
    # Secondary visual check only. Define rectangles on unmodified C frame 23.
    y,x=np.mgrid[4:512:8,4:512:8]
    l,t,r,b=(260,288,348,348) if k=='0036' else (198,298,316,366)
    box=(x>=l)&(x<r)&(y>=t)&(y<b)
    out['box']=dict(xyxy=[l,t,r,b],cells=int(box.sum()),
                    js={p:float(cache[p+'_js'][:,:,box].mean()) for p in PAIRS})
    out['layer_js']={p:cache[p+'_js_regions'][:,:,:,0].mean((0,2)).tolist() for p in PAIRS}
    return out
def main():
    metrics={}
    rows=[]
    for k in CLIPS:
        x=arr(k)
        metrics[k]=stats(k,x)
        meta=read(D/(k+'.json'))
        for name in x:
            if name.endswith('_regions'):
                for i,s in enumerate(meta['selected']):
                    for j,layer in enumerate(meta['layers']):
                        for f,(lip,other) in enumerate(x[name][i,j]):
                            rows.append([k,s,meta['schedule'][s],layer,meta['dimensions'][layer][0],f+16,name[:-8],float(lip),float(other)])
    with (D/'layer-frame.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        w=csv.writer(stream)
        w.writerow(['clip','index','timestep','layer','grid','frame','metric','in_mask','out_mask'])
        w.writerows(rows)
    (D/'metrics.json').write_text(json.dumps(metrics,indent=2,allow_nan=False))
    print('Checked',len(rows),'layer/frame measurements')
if __name__=='__main__': main()

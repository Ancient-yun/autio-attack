"""Build a fixed, clip-paired analysis from existing verified EVAL results. No model or network access."""
from pathlib import Path
import sys, csv, json, datetime as dt, statistics as st
sys.path.insert(0,str(Path(__file__).resolve().parent))
from deploy import D, RUN, read, sha
from sync import verify
from progress import summarize

def analyse():
    health=read(D/'health.json')
    assert health['run']==RUN and health['online']
    ids=sorted(health['verified'])
    manifest={r['clip']:r for r in csv.DictReader((D/'clips.csv').open(encoding='utf-8-sig'))}
    assert len(set(ids))==len(ids) and set(ids)<=set(manifest)
    table=[]
    grad=[]
    for k in ids:
        p=D/'out'/k
        meta=health['archives'][k]
        assert read(D/'archives'/(k+'.json'))==meta and sha((D/'archives'/(k+'.tgz')).read_bytes())==meta['sha256']
        verify(p,k,meta,manifest[k])
        conf=read(p/'syncnet.json')
        quality=read(p/'quality.json')
        cfg=read(p/'fit-config.json')
        assert set(map(tuple,cfg['probe']))<=set(map(tuple,cfg['schedule']))
        row=dict(clip=k,frames=cfg['frames'])
        for a in 'CMH':
            row['orig_'+a]=conf['original'][a]['confidence']
            row['match_'+a]=conf['matching'][a]['confidence']
            for field in ['lip_motion','upper_motion','upper_drift','tracked']:
                row[field+'_'+a]=quality[a][field]
            if a!='C':
                for field in ['snr','stoi','linf']:
                    row[field+'_'+a]=quality[a][field]
                probes=read(p/a/'result.json')['probe']
                assert len(probes)==len(cfg['probe'])
                row['probe_'+a]=st.fmean(probes)
        logs=[read(p/'H'/('%03d.json'%i)) for i in range(1,51)]
        ratio=[x['weight']*x['bridge_rms']/x['base_rms'] for x in logs]
        row['ratio_late']=st.median(ratio[5:])
        grad.append(ratio)
        for key,direction in [('orig',1),('match',1),('snr',-1),('stoi',-1),('probe',1),('lip_motion',1),('upper_drift',1)]:
            row['delta_'+key]=direction*(row[key+'_M']-row[key+'_H'])
        for field,key in [('gain','orig'),('matching_gain','match'),('d_snr','snr'),('d_stoi','stoi')]:
            assert row['delta_'+key]==meta[field]
        table.append(row)
    def col(key):return [r[key] for r in table]
    def stat(key):
        x=col('delta_'+key)
        return dict(**summarize(x),median=st.median(x),M=st.fmean(col(key+'_M')),H=st.fmean(col(key+'_H')))
    scores={a:stat(a) for a in ('orig','match','snr','stoi','probe','lip_motion','upper_drift')}
    a=sorted(col('delta_orig'))
    beyond=[int(r['frames']) for k,r in manifest.items() if k not in set(ids)]
    summary=dict(at=dt.datetime.fromtimestamp(health['at'],dt.timezone(dt.timedelta(hours=9))).strftime('%Y-%m-%d %H:%M KST'),
        n=len(table),statistics=scores,clean=st.fmean(col('orig_C')),clean_lip=st.fmean(col('lip_motion_C')),
        paired_sync_wins={arm:sum(r['orig_C']>r['orig_'+arm] for r in table) for arm in 'MH'},
        flipped=sum(r['delta_orig']*r['delta_match']<0 for r in table),
        probe_plus_sync=sum(r['delta_probe']>0 and r['delta_orig']>0 for r in table),
        corr=st.correlation(col('delta_orig'),col('delta_probe')),
        grad_ratio=[st.median(z for q in grad for z in q[i:j]) for i,j in [(0,1),(1,5),(5,50)]],
        both_quality_and_sync={side:sum(all(r['delta_'+f]*direction>0 for f in ('orig','snr','stoi')) for r in table) for side,direction in [('H',1),('M',-1)]},
        symmetric_trim=st.fmean(a[2:-2]),without_two_largest=st.fmean(a[:-2]),
        frames=st.fmean(col('frames')),remaining=st.fmean(beyond) if beyond else None,
        tracking_misses=[(r['clip'],a,r['frames']-r['tracked_'+a]) for r in table for a in 'CMH' if r['frames']!=r['tracked_'+a]])
    return summary,sorted(table,key=lambda r:-r['delta_orig'])

if __name__=='__main__':
    s,t=analyse()
    prefix='paired-'+str(len(t))
    path=D/(prefix+'.json')
    results=dict(summary=s,clips=t)
    path.write_text(json.dumps(results,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf-8')
    with (D/(prefix+'.csv')).open('w',encoding='utf-8-sig',newline='') as out:
        w=csv.DictWriter(out,fieldnames=list(t[0]))
        w.writeheader()
        w.writerows(t)
    print(path)
    print(json.dumps({k:v for k,v in s.items() if k!='statistics'}))

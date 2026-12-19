"""Read only these four logs and checked outputs. Does not start compute jobs."""
from pathlib import Path
from datetime import datetime
import json,sys
def read(p):return json.loads(p.read_text())
def summarize():
    run=Path.cwd()
    expected={'0063':['0036','0047'],'0031':['0077','0065'],'0032':['0037','0058'],'0072':['0020','0040']}
    clips={}
    result=dict(run=run.name,at=datetime.now().isoformat(timespec="seconds"),clips=clips)
    for slot,ids in expected.items():
        log=Path('logs')/('worker-'+slot+'.log')
        lines=log.read_text(errors='replace').splitlines() if log.is_file() else []
        jobs=[]
        for line in lines:
            if line.startswith('{"stage"'):
                try:jobs.append(json.loads(line))
                except ValueError:pass
        for k in ids:
            root=Path('out')/k
            entries=[r for r in jobs if r.get("clip")==k]
            valid=set((r['arm'],r['block']) for r in entries if r['stage']=='block')
            updates=set((r['arm'],r['update']) for r in entries if r['stage']=='update')
            final=[a for a in 'CMHRUF' if (root/(a+'-render.json')).exists()]
            phase="queued"
            latest=entries[-1] if entries else {}
            if latest:phase=latest['stage']
            if (root/'fit.ok').exists() and not (root/'sep.ok').exists():phase='separating'
            if (root/'sep.ok').exists() and len(final)<6:phase='rendering'
            if len(final)==6:phase='measuring'
            if (root/'complete.ok').is_file():
                phase="complete" if (root/'sync.ok').is_file() else 'sync_pending'
            elif lines and lines[-1].startswith('RESULT=') and phase!='queued':
                phase='stopped'
            clips[k]=dict(slot=slot,phase=phase,latest=latest,blocks=len(valid),updates=len(updates),videos=final)
            if (root/'quality.json').exists():
                a=read(root/'quality.json')['H']
                clips[k].update(audio=a['audio_pass'],visual=a['visual_pass'],snr=a['snr'],stoi=a['stoi'])
            if (root/'sync.ok').exists():
                sync=read(root/'syncnet.json')['original']
                clips[k]['scores']={a:r['confidence'] for a,r in sync.items()}
                clips[k]['gain']=sync['M']['confidence']-sync['H']['confidence']
    values=list(clips.values())
    result.update({x:sum(v[x] for v in values) for x in ('blocks','updates')})
    result['videos']=sum(len(v['videos']) for v in values)
    result['finished']=sum(v['phase']=='complete' for v in values)
    if result['finished']==8:
        n=sum(v['gain']>0 for v in values)
        mean=sum(v['gain'] for v in values)/8
        passes=sum(v['audio'] and v['visual'] for v in values)
        result.update(wins=n,mean_gain=mean,quality_passes=passes,gate=(n>=5 and mean>0 and passes>=7))
    return result
if __name__=='__main__':print(json.dumps(summarize(),allow_nan=False))

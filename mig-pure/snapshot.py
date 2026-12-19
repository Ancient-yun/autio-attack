"""Small, read-only remote snapshot. Do not start or change any worker."""
import csv, fcntl, json, time
from pathlib import Path


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


spec=read('protocol.json')
assert spec['run']==Path.cwd().name and spec['arms']==['P']
rows={r['clip']:r for r in csv.DictReader(Path('clips.csv').open(encoding='utf-8-sig'))}
data=dict(run=spec['run'],at=time.time(),workers={},clips={},archives={})
for slot,ids in spec['slots'].items():
    log=Path(f'logs/worker-{slot}.log')
    lock=Path(f'logs/{slot}.lock')
    active=False
    if lock.is_file():
        with lock.open('rb') as f:
            try:
                fcntl.flock(f,fcntl.LOCK_SH|fcntl.LOCK_NB)
            except BlockingIOError:
                active=True
    current=status=last=error=gpu=None
    stamps=[]
    blocks={}
    if log.exists():
        stamps.append(log)
        for line in log.read_text(errors='replace').splitlines():
            if line.startswith('START '):
                current=line.split()[1]
                last=error=status=None
            if line.startswith('COMPLETED '):
                current=last=None
            if line.startswith('RESULT='):
                status=int(line.split()[0][7:])
            if 'Error:' in line or 'Exception:' in line or line.startswith('AssertionError'):
                error=line[:250]
            if not line.startswith('{"stage":'):
                continue
            try:
                item=json.loads(line)
            except ValueError:
                continue
            if item['stage']=='device':
                gpu=item['gpu']
            if item['stage']=='block':
                blocks[item['clip'],item['arm'],item['block']]=item['seconds']
            if current and item.get('clip',current)==current:
                last={k:item[k] for k in ['stage','time','arm','block','total','update','index','timestep',
                                         'bridge_rms','seconds','peak_gib','timesteps'] if k in item}
    if current:
        stamps.extend(Path('logs').glob('*-'+current+'.log'))
    for k in ids:
        p=Path('out')/k
        n=int(rows[k]['blocks16'])
        m=Path('archives')/(k+'.json')
        if m.exists():
            data['archives'][k]=read(m)
        u=len(list((p/'P').glob('[0-9][0-9][0-9].json')))
        done={a:(p/(a+'-render.json')).exists() for a in ['donor','P']}
        count={a:n if done[a] else sum(b[:2]==(k,a) for b in blocks) for a in done}
        if k in data['archives']: stage='archived'
        elif k!=current: stage='waiting'
        elif not done['donor']: stage='donor'
        elif not (p/'fit.ok').exists(): stage='PGD'
        elif not (p/'sep.ok').exists(): stage='separation'
        elif not done['P']: stage='render'
        elif not (p/'quality.json').exists(): stage='quality'
        elif not (p/'sync.ok').exists(): stage='SyncNet'
        else: stage='archive'
        data['clips'][k]=dict(slot=slot,stage=stage,n=n,updates=u,video=int(done['P']),**count)
    data['workers'][slot]=dict(active=active,current=current,exit=status,error=error,gpu=gpu,last=last,
                               stamp=max([p.stat().st_mtime for p in stamps] or [0]))
print(json.dumps(data,allow_nan=False,separators=(',',':')))

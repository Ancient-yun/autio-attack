"""Transfer and verify the paired renders using only the already-open connection."""
from pathlib import Path, PurePosixPath
import sys, time, shutil, json, io, tarfile, math, traceback, datetime, os, re
sys.path.insert(0,str(Path(__file__).resolve().parent))
from deploy import HERE, D, RUN, read, sha, remote, blob
from progress import render

def atomic(path,data):
    tmp=path.with_name(path.name+'.partial')
    tmp.write_bytes(data)
    os.replace(tmp,path)

def verify(folder,k,meta,row):
    cfg=read(folder/'fit-config.json')
    assert cfg['clip']==k and cfg['donor']==row['donor'] and cfg['seed']==42
    assert cfg['updates']==50 and cfg['kl']==5 and cfg['frames']==int(row['frames'])
    assert cfg['alpha']==.0002 and cfg['epsilon']==.004 and cfg['stft']==5
    assert cfg['version']['protocol.json']==sha((D/'protocol.json').read_bytes())
    paired=read(folder/'relative.json')
    assert all(meta[key]==value for key,value in paired.items()) and meta['clip']==k
    q=read(folder/'quality.json')
    s=read(folder/'syncnet.json')
    clean=sha((folder/'clean.wav').read_bytes())
    assert clean==row['source_wav_sha256']
    for arm in 'CMH':
        video=sha((folder/(arm+'.mp4')).read_bytes())
        audio=sha((folder/arm/'050.wav').read_bytes()) if arm!='C' else clean
        r=read(folder/(arm+'-render.json'))
        assert r['frames']==cfg['frames'] and r['steps']==40 and r['seed']==42 and r['subject']==k
        assert video==r['video']==q[arm]['video'] and audio==r['audio']==q[arm]['audio']
        for label,wav in [('original',clean),('matching',audio)]:
            m=s[label][arm]
            assert m['audio']==wav and m['video']==video and math.isfinite(m['confidence'])
        if arm!='C':
            for i in range(1,51):
                step=read(folder/arm/('%03d.json'%i))
                assert step['arm']==arm and step['update']==i and step['clip']==k
            assert step['sha']==audio==read(folder/arm/'result.json')['sha']
            assert all(math.isfinite(q[arm][n]) for n in ('stoi','snr'))
    for label,field in [('original','gain'),('matching','matching_gain')]:
        assert paired[field]==s[label]['M']['confidence']-s[label]['H']['confidence']
    for field in ['snr','stoi']:
        assert paired['d_'+field]==q['H'][field]-q['M'][field]

def fetch(k,meta,row):
    assert re.fullmatch('[0-9]{4}',k) and re.fullmatch('[0-9a-f]{64}',meta['sha256'])
    pack=D/'archives'/(k+'.tgz')
    folder=D/'out'/k
    if not pack.exists() or sha(pack.read_bytes())!=meta['sha256']:
        data=remote('cat archives/'+k+'.tgz',timeout=220)
        if sha(data)!=meta['sha256']:raise ValueError('archive hash '+k)
        atomic(pack,data)
    with tarfile.open(pack,'r:gz') as tf:
        seen=set()
        for m in tf.getmembers():
            p=PurePosixPath(m.name)
            assert m.isfile() and not p.is_absolute() and '..' not in p.parts
            assert re.fullmatch(r'[a-zA-Z0-9_./-]+',m.name) and str(p)==m.name and m.name not in seen
            assert p.parts[:2] in [('out',k),('prep',k)] or m.name in ['logs/'+n+'-'+k+'.log' for n in ('quality','sync','sep')]
            seen.add(m.name)
        tf.extractall(D,filter='data')
    verify(folder,k,meta,row)
    atomic(D/'archives'/(k+'.json'),blob(meta))
    print('Verified',k,meta['sha256'],flush=True)

def tick():
    import csv
    rows={r['clip']:r for r in csv.DictReader((D/'clips.csv').open(encoding='utf-8-sig'))}
    spec=read(D/'protocol.json')
    assert set(rows)==set(spec['ids']) and len(rows)==50
    stamp=D/'health.json'
    try:
        data=json.loads(remote('python3 -B -',(HERE/'snapshot.py').read_bytes()))
        assert data['run']==RUN and set(data['clips'])==set(rows) and set(data['archives'])<=set(rows)
        assert set(data['workers'])==set(spec['slots'])
    except (Exception,SystemExit):
        if stamp.exists():
            previous=read(stamp)
            previous['online']=False
            previous['checked']=time.time()
            atomic(stamp,blob(previous))
            render(D,previous)
        raise
    data.update(online=True,checked=time.time(),verified=[],issues=[])
    for k,meta in sorted(data['archives'].items()):
        receipt=D/'archives'/(k+'.json')
        try:
            if not receipt.exists() or read(receipt)!=meta or not (D/'out'/k/'relative.json').exists():
                fetch(k,meta,rows[k])
            data['verified'].append(k)
        except (Exception,SystemExit):
            traceback.print_exc()
            data['issues'].append('복사 또는 검증 대기 '+k)
    for slot,w in data['workers'].items():
        if w['failed']:data['issues'].append(slot+' 작업 실패 '+', '.join(w['failed']))
        if w['exit'] not in (None,0):data['issues'].append(slot+' 종료 코드 '+str(w['exit']))
        if w['exit'] is None and w.get('active') is False:
            data['issues'].append(slot+' 작업 잠금 해제됨 · 종료 기록 확인 필요')
        if w['exit']==0 and any(k not in data['archives'] for k in spec['slots'][slot]):
            data['issues'].append(slot+' 종료 후 결과 누락')
        if w['exit'] is None and data['at']-w['updated']>900:
            data['issues'].append(slot+' 로그 15분 이상 변경 없음')
    data['blocks']=sum(c['blocks'] for c in data['clips'].values())
    data['updates']=sum(sum(c['updates'].values()) for c in data['clips'].values())
    data['videos']=sum(c['videos'] for c in data['clips'].values())
    ended=all(w['exit'] is not None for w in data['workers'].values())
    complete=ended and len(data['verified'])==50 and data['videos']==150 and data['updates']==5000 and data['blocks']==1616 and not data['issues']
    if complete and not (D/'verified-final.json').exists():
        for k in data['verified']:
            meta=data['archives'][k]
            assert sha((D/'archives'/(k+'.tgz')).read_bytes())==meta['sha256']
            verify(D/'out'/k,k,meta,rows[k])
        atomic(D/'verified-final.json',blob({k:m['sha256'] for k,m in data['archives'].items()}))
    data['all_done']=complete
    atomic(stamp,blob(data))
    render(D,data)
    print(datetime.datetime.now().isoformat(timespec='seconds'),data['faces'],'faces',data['blocks'],'blocks',data['updates'],'steps',data['videos'],'videos',len(data['verified']),'local',data['issues'],flush=True)
    if ended and len(data['verified'])==len(data['archives']):
        for slot in data['workers']:
            atomic(D/'logs'/('worker-'+slot+'.log'),remote('cat logs/worker-'+slot+'.log'))
        atomic(D/'logs'/'prep-faces.log',remote('cat logs/prep-faces.log'))
        return True
    return False

if __name__=='__main__':
    import msvcrt
    for sub in ('out','archives','logs'): (D/sub).mkdir(exist_ok=True)
    with open(D/'sync.lock','a+b') as guard:
        guard.seek(0)
        msvcrt.locking(guard.fileno(),msvcrt.LK_NBLCK,1)
        if sys.argv[1:]!=['watch']:tick()
        else:
            until=time.monotonic()+24*3600
            while time.monotonic()<until:
                try:
                    if tick():break
                except (Exception,SystemExit):
                    traceback.print_exc()
                time.sleep(120)

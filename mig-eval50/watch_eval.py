"""Periodic EVAL50 checks independent of the lifetime of the two-minute collector."""
import datetime as dt
import json
import msvcrt
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from deploy import D, HERE, RUN, blob, read, remote
from sync import atomic, tick

STAMP = D / 'health.json'
NOTICES = D / 'watch-notices.json'
KST = dt.timezone(dt.timedelta(hours=9))

def kst(t):
    return dt.datetime.fromtimestamp(t, KST).isoformat(timespec='seconds')

def check():
    # If the ordinary collector has gone away, perform one complete sync ourselves.
    # The two processes use the same Windows file lock and never write concurrently.
    with open(D / 'sync.lock', 'a+b') as guard:
        guard.seek(0)
        try:
            msvcrt.locking(guard.fileno(), msvcrt.LK_NBLCK, 1)
        except PermissionError:
            return 'background'
        try:
            tick()
        except (Exception, SystemExit) as exc:
            return 'sync_error_' + type(exc).__name__
    return 'scheduled'

def status():
    mode = check()
    data = read(STAMP)
    assert data['run'] == RUN
    online = data['online'] and not mode.startswith('sync_error') and time.time() - data['at'] < 300
    live = data
    if mode == 'background' and (not online or '--force' in sys.argv or data['issues']):
        try:
            live = json.loads(remote('python3 -B -', (HERE / 'snapshot.py').read_bytes(), timeout=60))
            assert live['run'] == RUN and len(live['clips']) == 50
            online = True
        except (Exception, SystemExit):
            live = data
            online = False
    pending = sorted(set(live['archives']) - set(data['verified']))
    workers = {}
    issues = []
    if not online:
        issues.append('원격 연결 또는 상태 수집 확인 필요')
    else:
        issues.extend(data['issues'])
        for slot,w in live['workers'].items():
            k = w['current']
            age = max(0, int(live['at']-w['updated']))
            workers[slot] = dict(clip=k, stage=live['clips'][k]['phase'] if k else None,
                active=w.get('active'), exit=w['exit'], failed=w['failed'], age_s=age, last_kst=kst(w['updated']))
            if w['exit'] is None and (age>900 or w.get('active') is False):
                issues.append(slot+' 작업 상태 확인 '+str(k))
            if w['exit'] not in (None,0) or w['failed']:
                issues.append(slot+' 작업 실패 '+','.join(w['failed']))
        if time.time()-data['at']>600 and not data['all_done']:
            issues.append('E 드라이브 수집 기록 지연')
    verified=len(data['verified'])
    total=sum(c['blocks'] for c in live['clips'].values())
    updates=sum(sum(c['updates'].values()) for c in live['clips'].values())
    videos=sum(c['videos'] for c in live['clips'].values())
    ended=online and all(w['exit'] is not None for w in live['workers'].values())
    complete=(data['all_done'] and ended and not issues and not pending and verified==50
              and (total,updates,videos)==(1616,5000,150) and (D/'verified-final.json').exists()
              and read(D/'verified-final.json')=={k:v['sha256'] for k,v in live['archives'].items()})
    if ended and not complete and not pending and not issues:
        issues.append('원격 종료 후 검증 항목 확인 필요')
    previous=read(NOTICES) if NOTICES.is_file() else {}
    threshold=max([m for m in (25,40) if verified>=m] or [0])
    issues=sorted(set(issues))
    reason='quiet'
    if complete and not previous.get('complete'):reason='complete'
    elif issues and issues!=previous.get('issues'):reason='check_problem'
    elif not issues and previous.get('issues'):reason='recovered'
    elif not issues and threshold>previous.get('threshold',0):reason='milestone'
    info=dict(run=RUN,reason=reason,mode=mode,online=online,remote_kst=kst(live['at']),
              local_snapshot_kst=kst(data['at']),remote_pairs=len(live['archives']),verified=verified,
              pending=pending,blocks=total,updates=updates,videos=videos,workers=workers,
              issues=issues,ended=ended,complete=complete)
    if complete:
        info['statistics']=read(D/'relative-summary.json')['statistics']
    atomic(D/'watch-status.json',blob(info))
    if '--ack' in sys.argv and reason!='quiet':
        atomic(NOTICES,blob(dict(reason=reason,threshold=threshold,issues=issues,complete=complete,
                                 verified=verified,at=kst(time.time()))))
    return info

if __name__=='__main__':
    print(json.dumps(status(),ensure_ascii=False,indent=2))

"""Read ongoing DEV8 status and compare successful exports with their local receipts."""
import datetime as dt
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from track_local import D, RUN, REMOTE, h

REMOTE_CHECK = r"""
from pathlib import Path
import os, sys, time, json, fcntl, hashlib
os.chdir(sys.argv[1])
sys.path.insert(0,os.getcwd())
from run_summary import summarize
r=summarize()
now=time.time()
r["workers"]={}
for slot in sorted(set(c['slot'] for c in r['clips'].values())):
    log=Path("logs")/("worker-"+slot+".log")
    lock=Path("logs")/(slot+".lock")
    active=False
    if lock.exists():
        with lock.open("rb") as f:
            try:fcntl.flock(f,fcntl.LOCK_SH|fcntl.LOCK_NB)
            except BlockingIOError:active=True
    related=[k for k,c in r["clips"].items() if c["slot"]==slot]
    paths=[log]+[Path("logs")/(prefix+"-"+k+".log") for k in related for prefix in ("sep","quality","sync")]
    last=max([p.stat().st_mtime for p in paths if p.exists()] or [0])
    lines=log.read_text(errors="replace").splitlines() if log.exists() else []
    tail=lines[-1] if lines else ""
    err=[x[:180] for x in lines if "Error:" in x or x.startswith('RESULT=') or 'SYNC_PENDING' in x]
    r["workers"][slot]=dict(active=active,age_s=int(now-last),exit=tail[:90] if tail.startswith('RESULT=') else None,
                           errors=err[-3:] if not active else [])
for k,c in r['clips'].items():
    folder=Path("out")/k
    c["arms"]=[]
    for a in "HMRUF":
        info=folder/a/"result.json"
        if not info.is_file():continue
        data=json.loads(info.read_text())
        wav=folder/a/"050.wav"
        if data['completed']!=50 or not wav.exists() or hashlib.sha256(wav.read_bytes()).hexdigest()!=data['sha']:
            c["bad_wav"]=a
        c['arms'].append(a)
    if (folder/"complete.ok").exists():
        c['complete_age_s']=int(now-(folder/'complete.ok').stat().st_mtime)
print(json.dumps(r,allow_nan=False))
"""

def live():
    h.check_exe()
    if not h.has_upstream():
        raise ConnectionError("inactive")
    cmd=" ".join(h.SSH+['-T','gdebug02','python3 -B - '+REMOTE])
    p=subprocess.run(h.OPTIONS+['-batch','-T',cmd],input=REMOTE_CHECK.encode("ascii"),
                     stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=45,
                     creationflags=h.NO_WINDOW,check=True)
    r=json.loads(p.stdout)
    assert r["run"]==RUN and len(r["clips"])==8 and len(r["workers"])==4
    return r

def audit(r,local_age):
    issues=[]
    if local_age>360 and r["finished"]<8:
        issues.append("collector_stale")
    for slot,w in r.get('workers',{}).items():
        pending=any(c['slot']==slot and c['phase'] not in ('complete','sync_pending') for c in r['clips'].values())
        if pending and not w['active']:issues.append(slot+":worker_inactive")
        if pending and w['age_s']>480:issues.append(slot+":log_stalled")
    copied=[]
    for k,c in r["clips"].items():
        phase=c['phase']
        if phase in ('sync_pending','stopped'):issues.append(k+":"+phase)
        if c.get('bad_wav'):issues.append(k+":wav_hash")
        if phase!='complete':continue
        if c['updates']!=250 or set(c['videos'])!=set("CMHRUF") or len(c.get("scores",{}))!=6:
            issues.append(k+":outputs_incomplete")
        folder=D/'out'/k
        marker=D/(k+'-complete.tgz.verified')
        archive=D/(k+'-complete.tgz')
        try:
            if not marker.exists() or not archive.exists():raise FileNotFoundError
            q=json.loads((folder/'quality.json').read_text())
            if marker.read_text().strip()!=hashlib.sha256(archive.read_bytes()).hexdigest():
                issues.append(k+":archive_hash")
            elif all(hashlib.sha256((folder/(a+'.mp4')).read_bytes()).hexdigest()==q[a]['video'] for a in "CMHRUF"):
                copied.append(k)
            else:issues.append(k+":video_hash")
        except (OSError,ValueError,KeyError):
            if c.get("complete_age_s",600)>420:issues.append(k+":transfer_missing")
    return issues,copied

def main():
    progress=D/'progress.json'
    age=int(time.time()-progress.stat().st_mtime) if progress.exists() else 999999
    try:
        r=live()
        source='remote'
    except (OSError,subprocess.SubprocessError,ValueError,AssertionError) as e:
        source='last_local_snapshot'
        r=json.loads(progress.read_text())
    issues,copied=audit(r,age)
    if source!='remote':issues.append('remote_check_unavailable')
    report=dict(observed=dt.datetime.now().astimezone().isoformat(timespec='seconds'),source=source,
                local_age_s=age,issues=issues,verified=copied,all_done=len(copied)==8 and not issues,**r)
    target=D/'health.json'
    tmp=target.with_suffix('.writing')
    tmp.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    tmp.replace(target)
    print(json.dumps({k:report[k] for k in ('at','source','local_age_s','blocks','updates','videos','finished','verified','issues','all_done')}))
    for k,c in report['clips'].items():
        if c['phase']=='queued':continue
        x=c['latest']
        print(k,'MIG'+c['slot'],c['phase'],x.get('arm',''),x.get('update',''),c['updates'],len(c['videos']),'done='+''.join(c.get('arms',[])))
    if 'gate' in r:print('wins',r['wins'],'mean_gain',r['mean_gain'],'quality',r['quality_passes'],'gate',r['gate'])
if __name__=='__main__':main()

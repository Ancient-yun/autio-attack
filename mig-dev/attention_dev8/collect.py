"""Extend the two-clip read-only attention replay. Use an existing Hangang SSH only."""
from pathlib import Path
import sys, json, hashlib, shlex, time, subprocess

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / 'attention_video'
sys.path.insert(0, str(BASE))
import transport as tr

CLIPS = ('0037','0020','0040','0058','0065','0047')
OUT = tr.run.D/'attention-dev8'
REMOTE = tr.run.RUNS + '/fb-attn-dev8-20261218-0401'
def sha(data):
    return hashlib.sha256(data).hexdigest()
def remote(command, content=b'', timeout=160):
    return tr.exec_existing('cd '+shlex.quote(REMOTE)+'; '+command,content,timeout)
def sources():
    code=(BASE/'capture.py').read_text(encoding='utf-8')
    assert code.count("('0036','0077')")==2
    code=code.replace("('0036','0077')",repr(CLIPS)).replace('Two DEV8 clips only.','Six remaining DEV8 clips.')
    env=(BASE/'environment.sh').read_text().replace(tr.REMOTE.split('/')[-1], REMOTE.split('/')[-1])
    launch=(BASE/'launch.sh').read_text().replace('timeout 800s','timeout 2900s')
    assert REMOTE.split('/')[-1] in env and 'timeout 2900s' in launch
    return {k:v.encode() for k,v in [('capture.py',code),('environment.sh',env),('launch.sh',launch)]}
def prepare():
    tr.exec_existing('mkdir -m 700 '+REMOTE)
    OUT.mkdir(exist_ok=True)
    src=OUT/'source'
    src.mkdir(exist_ok=True)
    for name,data in sources().items():
        assert remote('cat > '+name+'; sha256sum '+name,data).decode().split()[0]==sha(data)
        (src/name).write_bytes(data)
    print('Prepared',REMOTE,flush=True)
def start():
    print(remote('test ! -e done.json; nohup bash launch.sh </dev/null >>launcher.log 2>&1 & echo $!; sleep 4; tail -n 8 launcher.log capture.log').decode())
def status():
    print(remote('date -Is; tail -n 8 launcher.log capture.log; ls -1 ????.json done.json 2>/dev/null || true').decode())
def fetch():
    ready=remote('for p in ????.json done.json; do if test -s "$p"; then echo "$p"; fi; done').decode().split()
    for k in CLIPS:
        if k+'.json' not in ready:continue
        if (OUT/(k+'.json')).exists() and (OUT/(k+'.npz')).exists():
            assert loadhash(k)
            continue
        meta=remote('cat '+k+'.json')
        record=json.loads(meta)
        assert record['clip']==k and record['run']==tr.run.D.name
        target=OUT/(k+'.npz')
        if target.exists() and sha(target.read_bytes())==record['npz_sha']:
            data=None
        else:
            data=remote('cat '+k+'.npz',timeout=280)
            assert sha(data)==record['npz_sha']
            target.with_suffix('.part').write_bytes(data)
            target.with_suffix('.part').replace(target)
        (OUT/(k+'.json')).write_bytes(meta)
        print('Verified',k,record['arms']['C']['frames'],target.stat().st_size,flush=True)
    if 'done.json' in ready:
        b=remote('cat done.json')
        summary=json.loads(b)
        assert summary['capture_sha']==sha(sources()['capture.py'])
        assert set(summary['results'])==set(CLIPS)
        for k,v in summary['results'].items():
            assert sha((OUT/(k+'.json')).read_bytes())==v
        (OUT/'done.json').write_bytes(b)
        print('Complete',summary['seconds'])
    (OUT/'capture.log').write_bytes(remote('cat capture.log'))
def loadhash(k):
    meta=json.loads((OUT/(k+'.json')).read_text())
    return meta['npz_sha']==sha((OUT/(k+'.npz')).read_bytes())
def receive():
    # Only follow the dedicated replay. No logins, launches, or resubmissions.
    python=Path.home()/'mute-local/envs/hallo/Scripts/python.exe'
    deadline=time.monotonic()+3100
    while time.monotonic()<deadline:
        live=remote("date -Is; grep -E '^(arm |block |verified |RESULT=|No_idle_GPU|Traceback)' capture.log | tail -3").decode()
        print(live,flush=True)
        fetch()
        if 'No_idle_GPU' in live or 'Traceback' in live or ('RESULT=' in live and 'RESULT=0 ' not in live):
            raise RuntimeError('Review capture.log')
        for k in CLIPS:
            if (OUT/(k+'.json')).exists() and not (OUT/'media'/(k+'-videos.json')).exists():
                subprocess.run([str(python),str(HERE/'media.py'),k],check=True)
        if (OUT/'done.json').exists():
            assert all(loadhash(k) for k in CLIPS)
            return
        time.sleep(75)
    raise TimeoutError('Collection window expired')
if __name__=='__main__':
    for op in sys.argv[1:]:
        {'prepare':prepare,'start':start,'status':status,'fetch':fetch,'receive':receive}[op]()

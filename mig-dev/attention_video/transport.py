"""Only transfer the two-clip diagnostic on the existing SSH connection."""
import hashlib, shlex, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import track_local as run

OUT = run.D / 'attention-full-video'
REMOTE = run.RUNS + '/fb-attn-video-0036-0077-20261218-0334'
host = run.h

def exec_existing(command, content=b'', timeout=130):
    host.check_exe()
    if not host.has_upstream():
        raise ConnectionError('No existing SSH connection')
    script='set -eu; umask 077; test "$(hostname -s)" = gdebug02; ' + command
    command=' '.join(host.SSH+['-T','gdebug02',shlex.quote(script)])
    a=subprocess.run(host.OPTIONS+['-batch','-T',command],input=content,
                     stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=timeout,
                     creationflags=host.NO_WINDOW)
    if a.stderr:print(a.stderr.decode(errors='replace')[-1100:],file=sys.stderr)
    if a.returncode:
        print(a.stdout.decode(errors='replace')[-2000:])
        raise SystemExit(a.returncode)
    return a.stdout

if __name__ == '__main__':
    action,*names=sys.argv[1:]
    if action=='setup':
        exec_existing('mkdir -m 700 '+REMOTE)
    elif action=='put':
        for file in names:
            assert file in ('environment.sh','capture.py','check.sh','launch.sh')
            data=(HERE / file).read_bytes().replace(b'\r\n',b'\n')
            digest=exec_existing('cd '+REMOTE+'; cat > '+file+'; sha256sum '+file,data).decode()
            assert digest.split()[0]==hashlib.sha256(data).hexdigest()
            print(digest,end='')
    elif action=='get':
        for name in names:
            assert Path(name).name==name and name.endswith(('.npz','.json','.log','.png','.csv'))
            data=exec_existing('cd '+REMOTE+'; cat '+shlex.quote(name))
            sha=exec_existing('cd '+REMOTE+'; sha256sum '+shlex.quote(name)).decode().split()[0]
            assert hashlib.sha256(data).hexdigest()==sha
            (OUT/name).write_bytes(data)
            print(name,len(data),sha)
    elif action=='run':
        assert names[0] in ('check.sh','launch.sh')
        print(exec_existing('cd '+REMOTE+'; bash '+names[0], timeout=1450).decode(errors='replace'))

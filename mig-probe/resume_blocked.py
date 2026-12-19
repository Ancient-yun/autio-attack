"""Recover only the probe's own stopped verification after an interactive terminal pause."""
from pathlib import Path
import os,sys,signal,time,socket,subprocess
base=Path.cwd()
clip=sys.argv[1]
assert clip in ('0063','0031','0032','0072') and socket.gethostname().startswith('jupyter-mute-fb-'+clip+'-')
children={}
def status(p):
    return dict(line.split(':',1) for line in (p/'status').read_text().splitlines() if ':' in line)
for p in Path('/proc').glob('[0-9]*'):
    try:
        if p.stat().st_uid==os.getuid() and (p/'cwd').resolve()==base:
            children[int(p.name)]=(p,(p/'cmdline').read_bytes().split(b'\0'),status(p))
    except (PermissionError,FileNotFoundError,ProcessLookupError):pass
for pid,(p,args,s) in children.items():
    if args[1:4]!=[b'-u',b'pilot.py',clip.encode()] or not s['State'].strip().startswith('T'):continue
    for child,(q,opts,cs) in children.items():
        if int(cs['PPid'])!=pid or not cs['State'].strip().startswith('T'):continue
        if 'ffmpeg' not in Path(opts[0].decode()).name or not any(i.endswith(b'/C.partial.mp4') for i in opts):continue
        print('stopped baseline validation',clip,pid,child,flush=True)
        for target in (pid,child):
            try:
                os.kill(target,signal.SIGTERM)
                os.kill(target,signal.SIGCONT)
            except ProcessLookupError:pass
        time.sleep(3)
        break
subprocess.run(['ps','-eo','pid,stat,comm'])

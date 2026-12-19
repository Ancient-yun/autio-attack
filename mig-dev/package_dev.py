"""Copy a completed DEV clip to the run's archival directory. No weights or temporary tensors."""
from pathlib import Path
import hashlib,tarfile,json,os,sys
from run_summary import summarize
os.umask(0o077)
root=Path.cwd()
k=sys.argv[1]
assert root==Path('/scratch')/root.parents[2].name/'mute/runs/fb-dev8-20261218-0005'
summary=summarize()
entry=summary['clips'][k]
assert entry['phase'] in ('complete','sync_pending') and entry['updates']==250 and len(entry['videos'])==6
folder=Path('out')/k
archive=Path('/appsdata')/root.parents[2].name/'mute/results'/root.name
archive.mkdir(mode=0o700,exist_ok=True)
target=archive/(k+'-'+entry['phase']+'.tgz')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
if not target.exists():
    q=json.loads((folder/'quality.json').read_text())
    for a in 'CMHRUF':
        assert sha(folder/(a+'.mp4'))==q[a]['video']
        if a!='C':assert sha(folder/a/'050.wav')==q[a]['audio']
    files=[p for p in folder.rglob('*') if p.is_file() and 'cache' not in p.parts and p.suffix in ('.json','.wav','.mp4','.ok')]
    files+=[p for p in (Path('prep')/k).glob('*.json')]
    files+=[Path('logs')/('worker-'+entry['slot']+'.log')]
    files+=[p for p in Path('logs').glob('*-'+k+'.log')]
    files+=[Path('protocol.json'),Path('clips.csv'),Path('tasks.csv')]
    with tarfile.open(str(target)+'.tmp','w:gz',dereference=True) as t:
        for p in files:
            # The shared protocol and manifest link to the verified probe directory.
            base=root.parent if p.name in ('protocol.json','clips.csv') else root
            p.resolve().relative_to(base)
            t.add(str(p),arcname=str(p),recursive=False)
        p=Path('../../data/a86-full-20261214-1117')/(k+'_clean.wav')
        assert sha(p)==q['C']['audio']
        t.add(str(p),arcname=str(folder/'clean.wav'),recursive=False)
    Path(str(target)+'.tmp').replace(target)
print(sha(target),target.name)

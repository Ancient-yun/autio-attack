"""Only the matched TalkingHead-1KH 50 pairs. No development samples or quality gates."""
from pathlib import Path
import hashlib,os,csv,json,time,socket
ROOT=Path(__file__).resolve().parent
os.chdir(ROOT)
os.umask(0o077)
BASE=ROOT.parents[1]/'data'/'a86-full-20261214-1117'
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def save(path,x):
    path=Path(path)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(x,indent=2,allow_nan=False))
    tmp.replace(path)
SPEC=read('protocol.json')
rows={x['clip']:x for x in csv.DictReader(Path('clips.csv').open(encoding='utf-8-sig'))}
slots=SPEC['slots']
def where():
    prefix=SPEC.get('host_prefix','jupyter-fb-early-')
    return next(k for k in slots if socket.gethostname().startswith(prefix+k+'-'))
def log(stage,**row):print(json.dumps(dict(stage=stage,time=time.time(),**row),allow_nan=False),flush=True)
def clean(k):
    p=BASE/(k+'_clean.wav')
    assert sha(p)==rows[k]['experiment_wav_sha256']==rows[k]['source_wav_sha256']
    return p
assert sorted(rows)==sorted(sum(slots.values(),[]))==sorted(SPEC['ids'])
assert len(rows)==50 and all(x['split']=='eval' and x['stage']=='evaluation' for x in rows.values())
assert sha('clips.csv')==SPEC['manifest_sha256']['clips.csv']
assert sha('config.json')==SPEC['source_sha256']['visual-a40-pgd200-01/data/config.json']
assert sum(int(x['blocks16']) for x in rows.values())==404
assert SPEC['updates']==50 and SPEC['arms'] in (['P'],['D'])

assert SPEC['loss']=='flow_bridge_only'
for f,h in read('source_hashes.json').items():assert sha(f)==h,f

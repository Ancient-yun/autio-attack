from pathlib import Path
import hashlib,os,csv,json,time,socket
ROOT=Path(__file__).resolve().parent
os.chdir(ROOT)
os.umask(0o077)
BASE=ROOT.parents[1]/'data'/'a86-full-20261214-1117'
SPEC=json.loads(Path('protocol.json').read_text())
rows={x['clip']:x for x in csv.DictReader(Path('clips.csv').open(encoding='utf-8-sig')) if x['stage']=='development'}
slots={'0063':['0036','0047'],'0031':['0077','0065'],'0032':['0037','0058'],'0072':['0020','0040']}
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text())
def save(path,x):
    path=Path(path)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(x,indent=2,allow_nan=False))
    tmp.replace(path)
def where():
    return next(k for k in slots if socket.gethostname().startswith('jupyter-mute-fb-'+k+'-'))
def log(stage,**row):print(json.dumps(dict(stage=stage,time=time.time(),**row),allow_nan=False),flush=True)
def clean(k):
    p=BASE/(k+'_clean.wav')
    assert sha(p)==rows[k]['experiment_wav_sha256']==rows[k]['source_wav_sha256']
    return p
assert sorted(rows)==sorted(sum(slots.values(),[]))==sorted(SPEC['stages']['development']['ids'])
assert sha('clips.csv')==SPEC['manifest_sha256']['clips.csv']
assert sha('config.json')==SPEC['source_sha256']['visual-a40-pgd200-01/data/config.json']
assert sum(int(x['blocks16']) for x in rows.values())==61

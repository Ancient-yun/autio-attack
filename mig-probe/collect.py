"""Collect only this run's validated artifacts. Excludes venvs and weights."""
import json, sys, os, hashlib, tarfile, statistics as st, shutil
from pathlib import Path

root=Path(__file__).resolve().parent
os.chdir(root)
os.umask(0o077)
assert root.parent.name=="runs" and root.name.startswith("fb-mig-")
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text())
def logs(p):
    return [json.loads(row) for row in p.read_text(errors="replace").splitlines() if row.startswith('{"stage"')]
def dump(path,obj):path.write_text(json.dumps(obj,indent=2,allow_nan=False))
meta=load(Path("protocol.json"))
for file,h in load(Path("integrity.json")).items():assert sha(file)==h
result={}
for clip in meta['stages']['probe']['ids']:
    d=Path("out")/clip
    assert (d/"complete.ok").exists()
    fit=logs(Path("logs")/(clip+"-fit.log"))
    verify=logs(Path("logs")/(clip+"-verify.log"))
    assert [r['file'] for r in verify if r['stage']=='render']==['M.mp4','H.mp4']
    clean=Path("../../runs/vis-a40-pgd200-20261214-01/data")/clip/"clean.wav"
    shutil.copyfile(clean,d/"clean.wav")
    q=load(d/"quality.json")
    sep=load(d/"separation.json")
    for arm in ("C","H","M"):
        assert q[arm]['frames']==16 and q[arm]['linf']<=.004
        assert sha(d/(arm+'.mp4'))==q[arm]['video']
        assert sha(clean if arm=="C" else d/arm/"020.wav")==q[arm]['audio']==sep[arm]['source']
        if arm!='C':assert sha(d/arm/"vocals.wav")==sep[arm]['vocal']
    ss=[r for r in fit if r["stage"]=="post_update"]
    assert len(ss)==40 and [(r['arm'],r['update']) for r in ss]==[(a,i) for a in ('H','M') for i in range(1,21)]
    for r in ss:
        if "sha" in r:assert sha(d/r['arm']/("%03d.wav"%r['update']))==r['sha']
    assert all(0<r['bridge_rms']<float('inf') and r["ddim_index"]==[8,16,24,32][i%4] for i,r in enumerate(ss[:20]))
    assert ss[0]['finite_difference']>0 and ss[0]['linear_prediction']>0
    residual=[r['residual'] for r in fit if r["stage"]=="endpoint"][-1]
    assert residual<=1e-5
    bank=next(r for r in fit if r["stage"]=="held_states")
    renders=[r for r in fit+verify if r["stage"]=="render"]
    assert all(r['steps']==40 and sha(d/r['file'])==r['output_sha'] for r in renders)
    stats=dict(bridge_min_grad=min(r["bridge_rms"] for r in ss[:20]),residual=residual,
               objective_clean=st.mean(bank["original"]),objective_H=st.mean(bank["updated"]),
               peak_gib=max(r['peak_gib'] for r in ss),H_s=sum(r['seconds'] for r in ss[:20]),
               M_s=sum(r['seconds'] for r in ss[20:]),render_s={r["file"]:r["seconds"] for r in renders},
               start=[r['time'] for r in fit if r['stage']=='gpu'][-1],end=renders[-1]['time'],
               finite_difference=ss[0]['finite_difference'],linear_prediction=ss[0]['linear_prediction'])
    result[clip]=dict(stats=stats,quality=q)
    dump(d/"updates.json",ss)
dump(Path("summary.json"),result)
files=[p for p in Path("out").rglob("*") if p.is_file() and p.suffix in (".json",".mp4",".wav",".npy")]
files+=list(Path('logs').glob("0*.log"))
files+=[Path(p) for p in ["summary.json","protocol.json","clips.csv","src.tgz","measure.py","measure_env.sh","finish.sh","post.sh","separate.py","sepenv.sh","collect.py","integrity.json"]]
dump(Path("sha256.json"),{str(p):sha(p) for p in files})
with tarfile.open("result.tmp","w:gz") as t:
    for p in files+[Path("sha256.json")]:
        assert not p.is_symlink()
        t.add(p,arcname=str(p),recursive=False)
target=Path("result.tgz")
Path("result.tmp").replace(target)
print(sha(target),target.stat().st_size,flush=True)
archive=Path('/appsdata')/root.parents[2].name/'mute/results'/root.name
archive.mkdir(exist_ok=True,mode=0o700)
if not (archive/target).exists():
    shutil.copyfile(target,archive/"partial.tgz")
    assert sha(archive/"partial.tgz")==sha(target)
    (archive/"partial.tgz").replace(archive/target)
assert sha(archive/target)==sha(target)
print("ARCHIVED",archive/target,flush=True)

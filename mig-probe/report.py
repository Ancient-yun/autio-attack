"""Package measured results and 12 original MP4 files as one offline Korean report."""
import sys, json, base64, statistics, datetime as dt, hashlib
from pathlib import Path
out=Path(sys.argv[1])
data=json.loads((out/'summary.json').read_text())
files=json.loads((out/'sha256.json').read_text())
assert all(hashlib.sha256((out/p).read_bytes()).hexdigest()==h for p,h in files.items())
templates=Path(__file__).with_name('report.html').read_text(encoding='utf-8')
films={}
for k,row in data.items():
    films[k]={}
    for a in "CMH":
        p=out/"out"/k/(a+".mp4")
        assert hashlib.sha256(p.read_bytes()).hexdigest()==row['quality'][a]['video']
        films[k][a]="data:video/mp4;base64,"+base64.b64encode(p.read_bytes()).decode()
s=[v['stats'] for v in data.values()]
h=[v['quality']['H'] for v in data.values()]
means=[statistics.mean(x[key] for x in s) for key in ('H_s','M_s')]
render=[r for x in s for key,r in x['render_s'].items() if key!='cache.mp4']
runtime=max(x['end'] for x in s)-min(x['start'] for x in s)
end=dt.datetime.fromtimestamp(max(x['end'] for x in s),dt.timezone(dt.timedelta(hours=9)))
summary=dict(H=means[0],M=means[1],runtime=runtime,end=end.strftime('%H:%M:%S'),render=statistics.mean(render),audio=sum(v['audio_pass'] for v in h),visual=sum(v['visual_pass'] for v in h),improved=sum(x['objective_H']<x['objective_clean'] for x in s))
payload=dict(rows=data,films=films,summary=summary)
html=templates.replace('/*PAYLOAD*/',json.dumps(payload,ensure_ascii=False,allow_nan=False,separators=(',',':')))
(out/'index.html').write_text(html,encoding="utf-8")
print(summary)
for k,d in data.items():
    print(k,*(f"{a} {x['tracked']} {x.get('lip_motion',0):.6f} {x.get('upper_drift',0):.6f} {x['snr'] or 0:.2f} {x['stoi']:.4f}" for a,x in d['quality'].items() if a in ('C','M','H')))

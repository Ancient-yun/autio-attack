"""Read-only progress snapshot. Run via the shared SSH connection from the experiment directory."""
import csv, fcntl, json, time
from pathlib import Path

def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))

spec=read("protocol.json")
assert Path.cwd().name==spec["run"] and len(spec["ids"])==50 and spec["updates"]==50
rows={r["clip"]:r for r in csv.DictReader(Path("clips.csv").open(encoding="utf-8-sig"))}
now=time.time()
result=dict(run=spec["run"],at=now,workers={},clips={},archives={},faces=len(list(Path("prep").glob("*/face.json"))))
for slot,ids in spec["slots"].items():
    path=Path("logs/worker-"+slot+".log")
    curr=None
    failed=[]
    status=None
    events={}
    gpu=None
    last=None
    if path.exists():
        for line in path.read_text(errors="replace").splitlines():
            if line.startswith("START "):
                curr=line.split()[1]
                failed=[k for k in failed if k!=curr]
                last=status=None
            elif line.startswith("FAILED "):
                failed.append(line.split()[1])
                curr=None
            elif line.startswith("COMPLETED "):
                curr=None
            elif line.startswith("RESULT="):
                status=int(line.split()[0].split("=")[1])
            elif line.startswith('{"stage":'):
                try: event=json.loads(line)
                except ValueError:continue
                if event["stage"]=="device":
                    gpu=event["gpu"]
                if curr and event.get("clip",curr)==curr:
                    last={k:event[k] for k in ("stage","time","arm","block","total","update","seconds","peak_gib") if k in event}
                if event["stage"]=="block":
                    events[(event["clip"],event["arm"],event["block"])]=event["seconds"]
    stamps=[path,Path("logs/prep-faces.log")]
    if curr: stamps.extend(Path("logs").glob("*-"+curr+".log"))
    updated=max([p.stat().st_mtime for p in stamps if p.exists()] or [0])
    # A live worker holds an exclusive flock for its entire queue, including model loads.
    active=None
    lock=Path("logs")/(slot+".lock")
    if lock.is_file():
        try:
            with lock.open("rb") as f:
                try:
                    fcntl.flock(f,fcntl.LOCK_SH|fcntl.LOCK_NB)
                    active=False
                except BlockingIOError:
                    active=True
        except OSError:
            pass
    result["workers"][slot]=dict(current=curr,failed=failed,exit=status,last=last,gpu=gpu,updated=updated,
                                active=active,blocks=len(events),seconds=sum(events.values()))
    for k in ids:
        folder=Path("out")/k
        meta=Path("archives")/(k+".json")
        if meta.is_file():result["archives"][k]=read(meta)
        updates={a:len(list((folder/a).glob("[0-9][0-9][0-9].json"))) for a in "MH"}
        renders=[a for a in ["donor","C","M","H"] if (folder/(a+"-render.json")).is_file()]
        blocks=int(rows[k]["blocks16"])
        count=sum(max(blocks if a in renders else 0,sum(key[:2]==(k,a) for key in events)) for a in ["donor","C","M","H"])
        phase="waiting"
        if k in result["archives"]:phase="archived"
        elif k in failed:phase="failed"
        elif k==curr:
            if not (Path("prep")/k/"separation.json").exists():phase="separate"
            elif "donor" not in renders:phase="donor"
            elif not (folder/"fit.ok").exists():phase="H" if updates["H"]<50 else "M"
            elif not (folder/"sep.ok").exists():phase="separate2"
            elif len(renders)<4:phase="render "+next(a for a in "CMH" if a not in renders)
            elif not (folder/"quality.json").exists():phase="audio"
            elif not (folder/"sync.ok").exists():phase="sync"
            else:phase="packing"
        result["clips"][k]=dict(slot=slot,frames=int(rows[k]["frames"]),phase=phase,updates=updates,
                                blocks=count,render_total=4*blocks,videos=len(set(renders)&set("CMH")))
print(json.dumps(result,allow_nan=False,separators=(",",":")))

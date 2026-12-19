"""Summarize the last N minutes of logs/status.csv plus render progress and ETA on this host.
Standard library only, so it runs on render-only hosts with the system python3.

  python3 scripts/status_report.py --minutes 30 --plan clean_ref+mute_s0,clean_s0
  (--plan: comma-separated render groups in this host's order; '+' joins conditions
   rendered in one interleaved job list)
"""
import argparse
import csv
import datetime as dt
import glob
import json
import math
import os
import re
import wave

ROOT = os.environ.get("ROOT", os.path.expanduser("~/mute-repro"))
DS = os.environ.get("DS", "th1kh")


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def stat(rows, key):
    v = [num(r[key]) for r in rows if num(r.get(key)) is not None]
    if not v:
        return "n/a"
    return f"avg {sum(v) / len(v):.1f} (min {min(v):.0f}, max {max(v):.0f})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=int, default=30)
    ap.add_argument("--plan", default="clean_ref+mute_s0,clean_s0")
    args = ap.parse_args()
    plan = [tuple(g.split("+")) for g in args.plan.split(",")]

    rows = []
    if os.path.exists(f"{ROOT}/logs/status.csv"):
        with open(f"{ROOT}/logs/status.csv") as f:
            rows = [r for r in csv.DictReader(f) if r.get("gpu_util") not in (None, "")]
    win = rows[-args.minutes:]
    if not win:
        win = [{"time": "n/a", "disk_free": "n/a", "videos_done": "0"}]
        print("== no status samples yet")
    print(f"== host status window {win[0]['time']} - {win[-1]['time']} ({len(rows[-args.minutes:])} samples)")
    print(f"GPU util %      {stat(win, 'gpu_util')}")
    print(f"GPU mem MiB     {stat(win, 'gpu_mem_MiB')}")
    print(f"GPU power W     {stat(win, 'gpu_W')}   temp C {stat(win, 'gpu_C')}")
    print(f"CPU user %      {stat(win, 'cpu_us')}   iowait % {stat(win, 'cpu_wa')}   load1 {stat(win, 'load1')}")
    print(f"RAM used MiB    {stat(win, 'mem_used_MiB')}   render proc CPU % {stat(win, 'render_cpu')}")
    print(f"disk free       {win[-1]['disk_free']}")
    done0, done1 = int(num(win[0]['videos_done']) or 0), int(num(win[-1]['videos_done']) or 0)
    print(f"videos rendered: {done1} total, +{done1 - done0} in window")

    log_path = f"{ROOT}/videos/{DS}/render_log.jsonl"
    log = [json.loads(line) for line in open(log_path)] if os.path.exists(log_path) else []
    spc = None
    if log:
        recent = [r["sec"] / r["clips"] for r in log[-10:]]
        spc = sum(recent) / len(recent)
        print(f"recent speed: {spc:.1f} s per 16-frame clip; last: {log[-1]['output'].split('/')[-2]}/"
              f"{log[-1]['output'].split('/')[-1]} {log[-1]['sec']}s")

    clips = {}
    for p in glob.glob(f"{ROOT}/data/{DS}/clean_audio/*.wav"):
        with wave.open(p) as w:
            seq = math.ceil(w.getnframes() / w.getframerate() * 25)
        clips[os.path.basename(p)[:-4]] = math.ceil(seq / 16)
    t = dt.datetime.now()
    print("render ETA on this host (videos done / 50):")
    for group in plan:
        remaining = 0
        parts = []
        for c in group:
            have = [s for s in clips if os.path.exists(f"{ROOT}/videos/{DS}/{c}/{s}.mp4")]
            parts.append(f"{c} {len(have)}")
            remaining += sum(k for s, k in clips.items() if s not in have)
        if spc:
            t += dt.timedelta(seconds=remaining * spc)
        eta = "done" if not remaining else (f"ETA ~{t:%m-%d %H:%M}" if spc else "not started")
        print(f"  {', '.join(parts):45s} -> {eta}")
    vdir = f"{ROOT}/videos/{DS}"
    others = sorted(d for d in (os.listdir(vdir) if os.path.isdir(vdir) else [])
                    if os.path.isdir(f"{vdir}/{d}") and not d.startswith(".") and not any(d in g for g in plan))
    if others:
        print("  other conditions present: " + ", ".join(
            f"{d} {len(glob.glob(f'{ROOT}/videos/{DS}/{d}/[0-9][0-9][0-9][0-9].mp4'))}" for d in others))

    lines = []
    for name in ("pipeline_th1kh.log", "pipeline_main.log", "host_queue.log"):
        if os.path.exists(f"{ROOT}/logs/{name}"):
            lines += open(f"{ROOT}/logs/{name}", errors="replace").read().splitlines()
    # stage markers can land mid-line after a tqdm carriage-return stream
    stages = [l[l.index("=== "):] for l in lines if "=== [" in l or "=== PIPELINE" in l or "=== HOST" in l]
    fails = [l for l in lines if "FAILED" in l]
    print(f"queue stage: {stages[-1] if stages else 'n/a'}")
    print(f"failures: {len(fails)}" + ("".join(f"\n  {l}" for l in fails[-3:]) if fails else ""))
    for flag in ("PIPELINE DONE", "HOST QUEUE DONE"):
        if any(flag in l for l in lines):
            print(flag)
    summ = f"{ROOT}/results/{DS}/summary.json"
    if os.path.exists(summ):
        g = json.load(open(summ)).get("groups", {})
        for name in ("clean_ref", "mute", "clean"):
            if name in g:
                vals = ", ".join(f"{k} {v['mean']:.3f}" + (f"±{v['std']:.3f}" if v['n'] > 1 else "") + f"(n={v['n']})"
                                 for k, v in g[name].items() if not re.match(r"PESQ\(wb\)", k))
                print(f"results[{name}]: {vals}")


if __name__ == "__main__":
    main()

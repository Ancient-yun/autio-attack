"""Collect per-seed results into one table next to the paper's Table 1 numbers.

Reads results/<dataset>/<cond>/{syncnet,mlmd,mlmd_vs_real,fid}_summary/.csv and
results/<dataset>/mute_s<k>/audio_summary.csv, prints mean +/- std over the seeds found,
and writes results/<dataset>/summary.json.

  $MUTE_PY scripts/aggregate.py --dataset th1kh
"""
import argparse
import csv
import glob
import json
import os
import re

import numpy as np

PAPER = {  # Table 1, MUTE row and GT row
    "th1kh": {"mute": {"WER": 11.681, "STOI": 0.936, "PESQ": 2.522, "Sync": 1.332, "M-LMD": 1.627,
                       "FID": 3.183, "FVD": 2.363, "E-FID": 5.489},
              "gt": {"Sync": 5.656}},
    "celebvhq": {"mute": {"WER": 10.467, "STOI": 0.959, "PESQ": 2.940, "Sync": 2.152, "M-LMD": 1.693,
                          "FID": 2.756, "FVD": 1.790, "E-FID": 5.062},
                 "gt": {"Sync": 5.294}},
}


def read_one(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return next(csv.DictReader(f), None)


def mlmd_mean(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        for row in csv.reader(f):
            if row and row[0] == "MEAN":
                return float(row[1])
    return None


def cond_metrics(d):
    m = {}
    s = read_one(os.path.join(d, "syncnet_summary.csv"))
    if s:
        m["Sync"] = float(s["Mean_Confidence"])
    for key, name in (("M-LMD", "mlmd.csv"), ("M-LMD(real)", "mlmd_vs_real.csv")):
        v = mlmd_mean(os.path.join(d, name))
        if v is not None:
            m[key] = v
    fid = os.path.join(d, "fid.csv")
    if os.path.exists(fid):
        with open(fid) as f:
            for row in csv.reader(f):
                if len(row) >= 2 and row[0] in ("FID", "FVD", "E-FID"):
                    m[row[0]] = float(row[1])
    a = read_one(os.path.join(d, "audio_summary.csv"))
    if a:
        m.update({"WER": float(a["wer_mean_pct"]), "STOI": float(a["stoi"]),
                  "PESQ(nb)": float(a["pesq_nb"]), "PESQ(wb)": float(a["pesq_wb"])})
    return m


def main():
    root = os.environ.get("ROOT", os.path.expanduser("~/mute-repro"))
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="th1kh")
    args = ap.parse_args()
    res = os.path.join(root, "results", args.dataset)

    by_cond = {os.path.basename(d): cond_metrics(d) for d in sorted(glob.glob(os.path.join(res, "*"))) if os.path.isdir(d)}
    groups = {}
    for cond, m in by_cond.items():
        g = re.sub(r"_s\d+$", "", cond)
        groups.setdefault(g, []).append((cond, m))

    out = {"per_condition": by_cond, "groups": {}}
    paper = PAPER.get(args.dataset, {})
    for g, items in groups.items():
        keys = sorted({k for _, m in items for k in m})
        print(f"\n[{g}] seeds/conds: {[c for c, _ in items]}")
        out["groups"][g] = {}
        for k in keys:
            vals = np.array([m[k] for _, m in items if k in m], dtype=float)
            mu, sd = float(vals.mean()), float(vals.std(ddof=0))
            ref = paper.get("mute" if g == "mute" else "gt" if g == "clean_ref" else "", {}).get(k.split("(")[0])
            out["groups"][g][k] = {"mean": mu, "std": sd, "n": int(len(vals)), "paper": ref}
            print(f"  {k:12s} {mu:8.3f} +/- {sd:6.3f} (n={len(vals)})" + (f"   paper {ref}" if ref is not None else ""))
    with open(os.path.join(res, "summary.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()

"""Validate the original-length audio outputs, independently of the GPU workers."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from pystoi import stoi
import soundfile as sf


def analyze(base, phone):
    assert phone in ("a", "m", "schwa")
    source = base / "inputs"
    out = base / "results"
    audio = out / "audio" if phone == "a" else out / "extra" / phone
    suffix = "" if phone == "a" else "_" + phone
    rows = []
    for j in json.loads((source / f"manifest{suffix}.json").read_text()):
        cid = j["id"]
        rec = json.loads((audio / (cid + ".json")).read_text())
        fn = audio / f"{cid}_art_{phone}.wav"
        assert rec.get("phone", "a") == phone and rec["id"] == cid
        assert rec["target"].endswith(f"{cid}_target{suffix}.wav")
        for name in ("clean", "target"):
            path = source / (cid + "_" + name + (suffix if name == "target" else "") + ".wav")
            assert hashlib.sha256(path.read_bytes()).hexdigest() == j[name + "_sha256"]
        assert hashlib.sha256(fn.read_bytes()).hexdigest() == rec["sha256"]
        x, sr = sf.read(source / f"{cid}_clean.wav")
        y, rate = sf.read(fn)
        delta = y - x
        assert sr == rate == 16000 and len(x) == len(y) == j["samples"]
        assert np.isfinite(y).all() and 0 < np.abs(delta).max() <= 0.004001
        assert rec["hist"][-1]["step"] == 200 and rec["seed"] == 0
        before, after = [float(np.mean(rec[k]["cos_to_target_frame"])) for k in ("start", "end")]
        rows.append(dict(id=cid, phone=phone, split=j["split"], seconds=j["seconds"], gpu=rec["gpu"],
                         pgd_sec=rec["sec"], peak_mb=rec["peak_mb"], linf=float(np.abs(delta).max()),
                         snr_db=float(10*np.log10((x @ x)/(delta @ delta))), stoi=float(stoi(x,y,sr)),
                         cos_before=before, cos_after=after, gain=after-before))
    assert len(rows) == len(set(r["id"] for r in rows)) == 86
    with (out / f"audio_metrics{suffix}.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    summary = dict(phone=phone, n=len(rows), seconds=sum(r["seconds"] for r in rows),
                   devices=Counter(r["gpu"] for r in rows), improved=sum(r["gain"] > 0 for r in rows),
                   stoi_under_09=sum(r["stoi"] < 0.9 for r in rows),
                   max_linf=max(r["linf"] for r in rows), max_mb=max(r["peak_mb"] for r in rows))
    for key in ("cos_before", "cos_after", "snr_db", "stoi", "pgd_sec"):
        values = [r[key] for r in rows]
        summary[key] = dict(mean=float(np.mean(values)), median=float(np.median(values)),
                            min=min(values), max=max(values))
    (out / f"audio_summary{suffix}.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    print(json.dumps(summary, indent=2))
    return rows


if __name__ == "__main__":
    root = Path(sys.argv[1])
    conditions = sys.argv[2:] or ["a"]
    combined = [row for name in conditions for row in analyze(root, name)]
    if set(conditions) == {"a", "m", "schwa"} and len(combined) == 258:
        with (root / "results/all_audio.csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=combined[0].keys())
            writer.writeheader()
            writer.writerows(sorted(combined, key=lambda r: (r["id"], r["phone"])))

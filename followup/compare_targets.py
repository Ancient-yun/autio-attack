"""Score each waveform against all three targets on a selected device."""
import csv
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn.functional import normalize

from full_audio import MonoEncoder


PHONES = ("a", "m", "schwa")


@torch.no_grad()
def compare(base, model, conditions):
    start = time.monotonic()
    source, out = base / "inputs", base / "results"
    enc = MonoEncoder(str(model), torch.device(os.environ.get("SCORE_DEVICE", "cpu")))

    def features(path):
        _, x, frames = enc.load(str(path))
        return normalize(enc.feats(x, frames), dim=-1)

    rows = []
    for j in json.loads((source / "manifest.json").read_text()):
        cid = j["id"]
        targets = [features(source / (cid + "_target" + s + ".wav")) for s in ("", "_m", "_schwa")]
        for phone in conditions:
            if phone == "clean":
                wav = source / (cid + "_clean.wav")
            else:
                folder = out / "audio" if phone == "a" else out / "extra" / phone
                wav = folder / f"{cid}_art_{phone}.wav"
            x = features(wav)
            scores = [float((x * y).sum(-1).mean()) for y in targets]
            assert np.isfinite(scores).all()
            winner = PHONES[np.argmax(scores)]
            row = dict(id=cid, split=j["split"], input=phone, closest=winner,
                       a=scores[0], m=scores[1], schwa=scores[2])
            if phone != "clean":
                record = json.loads((folder / f"{cid}.json").read_text())
                reference = np.mean(record["end"]["cos_to_target_frame"])
                row["abs_gpu_diff"] = abs(row[phone] - reference)
                row["margin"] = row[phone] - max(row[k] for k in PHONES if k != phone)
            rows.append(row)
        if len(rows) % (10 * len(conditions)) == 0:
            print(cid, len(rows), round(time.monotonic() - start, 1), flush=True)
    name = out / ("cross_" + "_".join(conditions) + ".csv")
    with name.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "split", "input", "closest", *PHONES,
                                              "abs_gpu_diff", "margin"])
        writer.writeheader()
        writer.writerows(rows)
    for phone in conditions:
        data = [r for r in rows if r["input"] == phone]
        print(phone, len(data), [sum(r["closest"] == p for r in data) for p in PHONES],
              max(r.get("abs_gpu_diff", 0) for r in data))


if __name__ == "__main__":
    compare(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:] or ["clean", *PHONES])

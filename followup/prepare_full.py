"""Prepare every available TH1KH clip at its native length, including the last partial frame."""
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import soundfile as sf

from pilot_prep import SR, active_rms, synth


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare_extra(base):
    dest = base / "inputs"
    rows = json.loads((dest / "manifest.json").read_text())
    assert len({row["id"] for row in rows}) == 86
    for phone, offset in (("m", 1), ("schwa", 2)):
        extra = []
        for row in rows:
            cid = row["id"]
            wav = dest / f"{cid}_clean.wav"
            assert digest(wav) == row["clean_sha256"]
            x, rate = sf.read(wav, dtype="float32")
            assert rate == SR and len(x) == row["samples"]
            seed = row["target_seed"] + offset
            target = synth(phone, len(x), np.random.default_rng(seed))
            target = (target / (active_rms(target) + 1e-12) * active_rms(x)).astype(np.float32)
            assert np.isfinite(target).all() and np.max(np.abs(target)) > 0
            goal = dest / f"{cid}_target_{phone}.wav"
            sf.write(goal, target, SR, subtype="FLOAT")
            extra.append(dict(row, phone=phone, target_seed=seed, target_sha256=digest(goal)))
        (dest / f"manifest_{phone}.json").write_text(json.dumps(extra, indent=2))
        print(phone, len(extra), sum(r["samples"] for r in extra)/SR)


def prepare(base, pilot):
    raw, dest = base / "raw", base / "inputs"
    dest.mkdir(exist_ok=True)
    ids = sorted(p.stem for p in (raw / "audios").glob("*.wav"))
    held_out = set(json.loads((raw / "th1kh/pairs.json").read_text())["pairs"])
    seeds = {j["id"]: j["target_seed"] for j in json.loads(pilot.read_text())}
    assert len(ids) == 86 and len(held_out) == 50 and held_out <= set(ids)
    assert len(seeds) == 30 and not set(seeds) & held_out and set(seeds) <= set(ids)
    rows = []
    for cid in ids:
        src = raw / "audios" / (cid + ".wav")
        x, sr = sf.read(src, always_2d=True)
        assert sr == SR and np.isfinite(x).all()
        speech = x.mean(axis=1).astype(np.float32)
        # Retain the exact evaluation inputs and portrait assignment of the original reference run.
        if cid in held_out:
            ref, rate = sf.read(raw / "clean_audio" / src.name, dtype="float32")
            assert rate == sr and ref.shape == speech.shape
            assert np.max(np.abs(ref - speech)) <= 2/32768, cid
            speech = ref
            img = cv2.imread(str(raw / "portraits" / (cid + ".jpg")))
        else:
            cap = cv2.VideoCapture(str(raw / "videos" / (cid + ".mp4")))
            ok, img = cap.read()
            cap.release()
            assert ok, cid
            img = cv2.resize(img, (512, 512), interpolation=cv2.INTER_LANCZOS4)
        assert img is not None and len(speech) == len(x)
        seed = seeds.setdefault(cid, len(seeds) * 1000 + 1)
        target = synth("a", len(speech), np.random.default_rng(seed))
        target = (target / (active_rms(target) + 1e-12) * active_rms(speech)).astype(np.float32)
        assert np.isfinite(target).all() and np.max(np.abs(target)) > 0
        wav = dest / (cid + "_clean.wav")
        goal = dest / (cid + "_target.wav")
        sf.write(wav, speech, sr, subtype="FLOAT")
        sf.write(goal, target, sr, subtype="FLOAT")
        assert cv2.imwrite(str(dest / (cid + ".png")), img)
        rows.append(dict(id=cid, split="eval" if cid in held_out else "dev",
                         samples=len(x), seconds=len(x)/sr, frames=(len(x)+639)//640,
                         target_seed=seed, clean_sha256=digest(wav), target_sha256=digest(goal),
                         raw_sha256=digest(src)))
    assert len(set(seeds.values())) == len(rows)
    (dest / "manifest.json").write_text(json.dumps(rows, indent=2))
    print(len(rows), sum(r["samples"] for r in rows)/SR, sum((r["frames"]+15)//16 for r in rows))


if __name__ == "__main__":
    if sys.argv[2] == "--extra":
        prepare_extra(Path(sys.argv[1]))
    else:
        prepare(Path(sys.argv[1]), Path(sys.argv[2]))

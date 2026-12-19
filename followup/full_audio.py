"""Run study 1 at the 86 original lengths and check each saved waveform on disk."""
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import soundfile as sf
import torch

from protect_art import Encoder, protect


class MonoEncoder(Encoder):
    def load(self, path):
        # The staged waveform is already mono float32 at the model rate.
        raw, rate = sf.read(path, dtype="float32")
        assert rate == 16000 and raw.ndim == 1 and np.isfinite(raw).all()
        norm = np.squeeze(self.extractor(raw, sampling_rate=rate).input_values)
        return raw, torch.from_numpy(norm).unsqueeze(0).to(self.device), math.ceil(len(raw)/rate*25)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_one(enc, row, src, dst, gpu):
    cid = row["id"]
    phone = row.get("phone", "a")
    clean = src / f"{cid}_clean.wav"
    goal = src / (f"{cid}_target.wav" if phone == "a" else f"{cid}_target_{phone}.wav")
    assert sha(clean) == row["clean_sha256"] and sha(goal) == row["target_sha256"]
    path = dst / f"{cid}_art_{phone}.wav"
    tmp = path.with_suffix(".partial.wav")
    params = dict(eps=0.004, alpha=0.0002, steps=200, stft_weight=5.0)
    job = dict(audio=str(clean), out=str(tmp), target=str(goal), mode="art", seed=0)
    torch.cuda.reset_peak_memory_stats()
    result = protect(enc, job, list(range(1, 13)), **params)
    y, rate = sf.read(tmp)
    x, sr = sf.read(clean)
    assert sr == rate == 16000 and len(x) == len(y) == row["samples"]
    assert np.isfinite(y).all() and 0 < np.abs(y-x).max() <= params["eps"] + 1e-6
    assert result["seq_len"] == row["frames"] and result["hist"][-1]["step"] == params["steps"]
    result.update(**params, id=cid, phone=phone, samples=len(x), out=str(path), sha256=sha(tmp),
                  gpu=gpu, peak_mb=round(torch.cuda.max_memory_allocated()/1e6))
    rec = dst / f"{cid}.json"
    rec.with_suffix(".tmp").write_text(json.dumps(result, allow_nan=False))
    tmp.replace(path)
    rec.with_suffix(".tmp").replace(rec)
    return result


def main(src, root, gpu, phones):
    start = time.monotonic()
    torch.set_num_threads(1)
    assert torch.cuda.device_count() == 1
    print("device", gpu, torch.cuda.get_device_name(), torch.__version__, flush=True)
    rows = []
    for phone in phones:
        assert phone in ("a", "m", "schwa")
        file = "manifest.json" if phone == "a" else f"manifest_{phone}.json"
        batch = json.loads((src / file).read_text())
        assert len(set(r["id"] for r in batch)) == len(batch) == 86
        assert all(r.get("phone", "a") == phone for r in batch)
        rows.extend(batch)
        (root / phone).mkdir(exist_ok=True, parents=True)
    enc = MonoEncoder(str(src), torch.device("cuda"))
    from safetensors import safe_open
    conv = enc.model.encoder.pos_conv_embed.conv.parametrizations.weight
    with safe_open(str(src / "model.safetensors"), "pt", device="cpu") as f:
        for suffix, actual in (("g", conv.original0), ("v", conv.original1)):
            assert torch.equal(actual.cpu(), f.get_tensor("wav2vec2.encoder.pos_conv_embed.conv.weight_" + suffix))
    print("position weights verified", flush=True)
    print("encoder loaded", round(time.monotonic() - start, 2), flush=True)
    for row in sorted(rows, key=lambda r: -r["samples"]):
        dst = root / row.get("phone", "a")
        if (root / "STOP").exists():
            break
        cid = row["id"]
        if (dst / f"{cid}.json").exists():
            continue
        claim = dst / f"{cid}.lock"
        try:
            claim.touch(exist_ok=False)
        except FileExistsError:
            continue
        try:
            if (dst / f"{cid}.json").exists():
                continue
            res = run_one(enc, row, src, dst, gpu)
            print(time.strftime("%H:%M:%S"), dst.name, cid, row["seconds"], res["sec"], res["peak_mb"],
                  round(res["snr_db"], 2), flush=True)
        finally:
            claim.unlink(missing_ok=True)
    print("done", gpu, round(time.monotonic()-start, 2), round(time.process_time(), 2), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), sys.argv[4:] or ["a"])

"""Export and replay one fixed-length Hallo audio-encoder comparison.

The export uses the local experiment environment. Replay needs only PyTorch
and NumPy. It does not run the separator, optimize a waveform or render a face.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
import socket
import time

import numpy as np
import torch


NAMES = ("target", "clean", "art_a", "clean_vocals", "art_a_vocals")
SHAPE = (12, 125, 768)


def digest(path):
    h = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


class FixedLength(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, waveform):
        result = self.model(waveform, seq_len=125, output_hidden_states=True)
        return torch.stack(result.hidden_states[1:])[:, 0]


def evaluate(model, inputs, device):
    with torch.inference_mode():
        hidden = {}
        for name, sample in zip(NAMES, inputs):
            z = model(torch.from_numpy(sample).to(device))
            if tuple(z.shape) != SHAPE or not torch.isfinite(z).all():
                raise ValueError(f"Invalid hidden states for {name}")
            hidden[name] = z
        scores = {}
        for name in NAMES[1:]:
            layer = torch.nn.functional.cosine_similarity(
                hidden[name], hidden["target"], dim=-1).mean(1)
            scores[name] = {"all": layer.mean().item(), "last8": layer[4:].mean().item(),
                            "layers": layer.tolist()}
        return scores


def difference(reference, scores):
    return max(abs(x - y) for name in scores for x, y in
               zip(reference[name]["layers"], scores[name]["layers"]))


def export(root, dest):
    import soundfile as sf
    import transformers
    from protect_art import Encoder

    pilot = root / "pilot"
    wav = pilot / "render_in"
    cache = pilot / "cache/audio_preprocess"
    paths = [pilot / "data/0072/target_a.wav", wav / "0072_clean.wav", wav / "0072_art_a.wav",
             cache / "0072_clean_(Vocals)_Kim_Vocal_2-16k.wav",
             cache / "0072_art_a_(Vocals)_Kim_Vocal_2-16k.wav"]
    for name in ("0072_clean.wav", "0072_art_a.wav"):
        # FLOAT WAV headers may carry different PEAK chunk timestamps.
        x, sr = sf.read(wav / name)
        y, sr2 = sf.read(root / "study1-a30/render_in" / name)
        if sr != 16000 or sr2 != sr or not np.array_equal(x, y):
            raise ValueError(f"Input differs between runs: {name}")
    log = next(json.loads(line) for line in (pilot / "logs/protect.jsonl").read_text().splitlines()
               if "0072_art_a.wav" in line)
    weights = root / "hallo/pretrained_models/wav2vec/wav2vec2-base-960h"
    encoder = Encoder(str(weights), torch.device("cpu"))
    model = FixedLength(encoder.model).eval()
    inputs = np.stack([encoder.load(str(p))[1].numpy() for p in paths])
    if inputs.shape != (5, 1, 80000) or not np.isfinite(inputs).all():
        raise ValueError("Expected five mono, 16 kHz, five-second waveforms")
    scores = evaluate(model, inputs, "cpu")
    # These values are the rounded 0072 /a/ measurements in check_separator.txt.
    for key, expected in zip(NAMES[1:], (0.180, 0.832, 0.181, 0.876)):
        if abs(scores[key]["last8"] - expected) > 0.002:
            raise ValueError(f"Pilot mismatch: {key} {scores[key]['last8']}")
    with torch.no_grad():
        frozen = torch.jit.freeze(torch.jit.trace(model, torch.from_numpy(inputs[0])))
    error = difference(scores, evaluate(frozen, inputs, "cpu"))
    if error > 0.0001:
        raise RuntimeError(f"Export changed a layer score by {error}")
    dest.mkdir(parents=True, exist_ok=True)
    model_path = dest / "hallo-wav2vec-125.pt"
    torch.jit.save(frozen, str(model_path))
    np.save(dest / "inputs.npy", inputs, allow_pickle=False)
    ref = {"clip": "0072", "target": "a", "seconds": 5, "input": "normalized float32",
           "source_sha256": {p.name: digest(p) for p in paths},
           "model_source_sha256": digest(weights / "model.safetensors"),
           "settings": {k: log[k] for k in ("seed", "layers", "steps", "eps", "alpha", "stft_weight")},
           "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
           "sha256": {p.name: digest(p) for p in [model_path, dest / "inputs.npy"]},
           "scores": scores, "trace_max_error": error}
    write_json(dest / "reference.json", ref)
    print(f"Verified export: {error=}", flush=True)


def replay(folder, output, device):
    ref = json.loads((folder / "reference.json").read_text(encoding="utf-8"))
    for name in ("inputs.npy", "hallo-wav2vec-125.pt"):
        if digest(folder / name) != ref["sha256"][name]:
            raise ValueError(f"Checksum failure: {name}")
    inputs = np.load(folder / "inputs.npy", allow_pickle=False)
    if inputs.shape != (5, 1, 80000) or inputs.dtype != np.float32:
        raise ValueError("Unexpected model inputs")
    if device == "cuda":
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("Expected one visible CUDA device")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.cuda.set_device(0)
    model = torch.jit.load(str(folder / "hallo-wav2vec-125.pt"), map_location=device).eval()
    start = time.perf_counter()
    scores = evaluate(model, inputs, device)
    elapsed = time.perf_counter() - start
    error = difference(ref["scores"], scores)
    record = {"node": socket.gethostname(), "arch": platform.machine(),
              "torch": torch.__version__, "cuda": torch.version.cuda,
              "device": torch.cuda.get_device_name(0) if device == "cuda" else device,
              "inference_s": elapsed, "shape": SHAPE, "clip": ref["clip"],
              "scores": scores, "max_layer_abs_diff": error, "within_0.001": error <= 0.001}
    if device == "cuda":
        record["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
    write_json(output, record)
    print(json.dumps(record, allow_nan=False), flush=True)
    if error > 0.001:
        raise RuntimeError("Check layer differences against local CPU results")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--export-from", type=Path)
    parser.add_argument("--out", type=Path, default=Path("result.json"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.export_from:
        export(args.export_from, args.folder)
    else:
        replay(args.folder, args.out, args.device)

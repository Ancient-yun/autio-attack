"""Study 1: encoder-only audio protection that pulls every frame toward a sustained target sound.

Uses only Hallo's audio encoder (wav2vec2-base-960h through hallo.models.wav2vec.Wav2VecModel,
which interpolates to 25 fps video frames before the transformer). No generator, no portrait.

Losses (all minimized with signed-gradient PGD, as in MUTE protect_audio.py):
  art            L_art = mean over (layer l in L, frame t) of 1 - cos(z_lt(x'), z_lt(a))
                 This is frame-wise: z has shape [12, T, 768] and the cosine runs over 768.
  depart_frame   mean over (l, t) of cos(z_lt(x'), z_lt(x))      (true frame-wise departure)
  depart_mute    MUTE's actual L_emb: z reshaped to [12, T*768], one cosine per layer
                 (audio_loss.py _get_temporal_audio_emb_seq + forward_framewise_embedding_loss)
  + stft_weight * L_stft, copied from MUTE protect_audio.py (_build_stft_mask and
    _forward_stft_mask_consistency_loss, constants unchanged).

ε, α, steps, uniform init and the restore-to-waveform step all follow MUTE. ε and α are in
raw waveform units and are divided by the raw std, because the optimization runs on the
wav2vec-normalized waveform.

Jobs file: JSON list of {"audio", "out", "mode", "target" (art only), "seed"}.
Run from the hallo repo root so ./pretrained_models resolves.
"""
import argparse
import json
import math
import os
import time

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from transformers import Wav2Vec2FeatureExtractor

from hallo.models.wav2vec import Wav2VecModel

# --- copied from MUTE protect/protect_audio.py (commit e815943) ---
_STFT_MASK_SAMPLE_RATE = 16000
_STFT_MASK_N_FFT = 512
_STFT_MASK_HOP_LENGTH = 160
_STFT_MASK_WIN_LENGTH = 400
_STFT_MASK_MAG_PERCENTILE = 0.25
_STFT_MASK_MIN_FREQ_HZ = 80.0
_STFT_MASK_MAX_FREQ_HZ = 7600.0
_STFT_MASK_TIME_DILATION = 2
_STFT_MASK_FREQ_DILATION = 1
_STFT_MASK_SOFT_STRENGTH = 1.0


def _build_stft_mask(audio_ref):
    audio_float = audio_ref.detach().float()
    window = torch.hann_window(_STFT_MASK_WIN_LENGTH, device=audio_float.device, dtype=audio_float.dtype)
    stft = torch.stft(audio_float, n_fft=_STFT_MASK_N_FFT, hop_length=_STFT_MASK_HOP_LENGTH,
                      win_length=_STFT_MASK_WIN_LENGTH, window=window, center=True, return_complex=True)
    magnitude = stft.abs()
    freqs = torch.fft.rfftfreq(_STFT_MASK_N_FFT, d=1.0 / _STFT_MASK_SAMPLE_RATE).to(
        device=audio_float.device, dtype=audio_float.dtype)
    band = (freqs >= _STFT_MASK_MIN_FREQ_HZ) & (freqs <= _STFT_MASK_MAX_FREQ_HZ)
    threshold = torch.quantile(magnitude[:, band, :].reshape(-1), _STFT_MASK_MAG_PERCENTILE)
    keep_mask = torch.zeros_like(magnitude, dtype=audio_float.dtype)
    keep_mask[:, band, :] = (magnitude[:, band, :] >= threshold).to(audio_float.dtype)
    keep_mask = F.max_pool2d(
        keep_mask.unsqueeze(1),
        kernel_size=(2 * _STFT_MASK_FREQ_DILATION + 1, 2 * _STFT_MASK_TIME_DILATION + 1),
        stride=1, padding=(_STFT_MASK_FREQ_DILATION, _STFT_MASK_TIME_DILATION)).squeeze(1)
    keep_mask = (keep_mask > 0).to(audio_float.dtype)
    keep_mask = keep_mask * band.view(1, -1, 1).to(audio_float.dtype)
    return keep_mask, window, float(keep_mask.mean().item())


def _forward_stft_mask_consistency_loss(audio_adv, audio_ref, keep_mask, window):
    delta = (audio_adv - audio_ref).float()
    delta_stft = torch.stft(delta, n_fft=_STFT_MASK_N_FFT, hop_length=_STFT_MASK_HOP_LENGTH,
                            win_length=_STFT_MASK_WIN_LENGTH, window=window, center=True, return_complex=True)
    soft_mask = 1.0 - _STFT_MASK_SOFT_STRENGTH * (1.0 - keep_mask.to(delta_stft.real.dtype))
    projected_delta = torch.istft(delta_stft * soft_mask, n_fft=_STFT_MASK_N_FFT,
                                  hop_length=_STFT_MASK_HOP_LENGTH, win_length=_STFT_MASK_WIN_LENGTH,
                                  window=window, center=True, length=delta.shape[-1])
    if projected_delta.dim() == 1:
        projected_delta = projected_delta.unsqueeze(0)
    return F.mse_loss(delta, projected_delta.float())
# --- end of MUTE copy ---


class Encoder:
    def __init__(self, path, device):
        self.extractor = Wav2Vec2FeatureExtractor.from_pretrained(path, local_files_only=True)
        self.model = Wav2VecModel.from_pretrained(path, local_files_only=True).to(device).float().eval()
        self.model.requires_grad_(False)
        self.device = device

    def load(self, path):
        """Same as MUTE HalloNet.load_audio: librosa 16 kHz, then the wav2vec normalization."""
        import librosa

        raw, _ = librosa.load(path, sr=16000)
        norm = np.squeeze(self.extractor(raw, sampling_rate=16000).input_values)
        seq_len = math.ceil(len(norm) / 16000 * 25)
        return raw, torch.from_numpy(norm).float().unsqueeze(0).to(self.device), seq_len

    def feats(self, audio_norm, seq_len):
        """[12, T, 768] hidden states, layers 1..12, at 25 fps."""
        out = self.model(audio_norm, seq_len=seq_len, output_hidden_states=True)
        return torch.stack(out.hidden_states[1:], dim=0)[:, 0]


def framewise_cos(a, b):
    return F.cosine_similarity(a, b, dim=-1)  # [12, T]


def mute_cos(a, b):
    """MUTE's L_emb: per-layer cosine of the flattened [T*768] sequence."""
    return F.cosine_similarity(a.reshape(a.shape[0], -1), b.reshape(b.shape[0], -1), dim=-1)  # [12]


def protect(enc, job, layers, eps, alpha, steps, stft_weight):
    torch.manual_seed(int(job["seed"]))
    np.random.seed(int(job["seed"]))
    raw, x, seq_len = enc.load(job["audio"])
    raw_mean = float(np.mean(raw, dtype=np.float64))
    raw_std = float(np.sqrt(np.var(raw, dtype=np.float64) + 1e-7))
    eps_n, alpha_n = eps / raw_std, alpha / raw_std
    L = torch.tensor([l - 1 for l in layers], device=enc.device)

    with torch.no_grad():
        z_x = enc.feats(x, seq_len)
        z_a = None
        if job["mode"] == "art":
            a_raw, a, a_len = enc.load(job["target"])
            assert abs(len(a_raw) - len(raw)) <= 1, (len(a_raw), len(raw))
            z_a = enc.feats(a, seq_len)

    mask, window, keep = _build_stft_mask(x)

    def task_loss(z):
        if job["mode"] == "art":
            return (1 - framewise_cos(z[L], z_a[L])).mean()
        if job["mode"] == "depart_frame":
            return framewise_cos(z[L], z_x[L]).mean()
        if job["mode"] == "depart_mute":
            return mute_cos(z[L], z_x[L]).mean()
        raise ValueError(job["mode"])

    def report(z):
        r = {"cos_to_clean_frame": framewise_cos(z, z_x).mean(1).tolist()}
        if z_a is not None:
            r["cos_to_target_frame"] = framewise_cos(z, z_a).mean(1).tolist()
        return r

    with torch.no_grad():
        start = report(z_x)
        adv = x + (torch.rand_like(x) * 2 - 1) * eps_n
        adv = torch.minimum(torch.maximum(adv, x - eps_n), x + eps_n)

    hist = []
    t0 = time.time()
    for k in range(steps):
        adv = adv.detach().requires_grad_(True)
        lt = task_loss(enc.feats(adv, seq_len))
        ls = _forward_stft_mask_consistency_loss(adv, x, mask, window)
        loss = lt + stft_weight * ls
        g, = torch.autograd.grad(loss, [adv])
        with torch.no_grad():
            adv = adv - g.sign() * alpha_n
            adv = torch.minimum(torch.maximum(adv, x - eps_n), x + eps_n)
        if k == 0 or (k + 1) % 20 == 0:
            hist.append({"step": k + 1, "task": float(lt), "stft": float(ls)})
    elapsed = time.time() - t0

    with torch.no_grad():
        end = report(enc.feats(adv, seq_len))
    # restore to the raw waveform exactly like MUTE _restore_hallo_audio_to_waveform
    out = adv.detach().double().squeeze(0).cpu().numpy() * raw_std + raw_mean
    e = max(eps - 1e-6, 0.0)
    out = np.clip(np.clip(out, raw - e, raw + e), -1, 1).astype(np.float32)
    os.makedirs(os.path.dirname(os.path.abspath(job["out"])), exist_ok=True)
    sf.write(job["out"], out, 16000, subtype="FLOAT")
    d = out - raw
    snr = 10 * np.log10(np.sum(raw.astype(np.float64) ** 2) / (np.sum(d.astype(np.float64) ** 2) + 1e-20))
    return {"out": job["out"], "mode": job["mode"], "target": job.get("target"), "seed": job["seed"],
            "layers": layers, "seq_len": seq_len, "stft_keep": keep, "sec": round(elapsed, 1),
            "linf": float(np.abs(d).max()), "snr_db": float(snr), "start": start, "end": end, "hist": hist}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--log", required=True)
    ap.add_argument("--wav2vec", default="./pretrained_models/wav2vec/wav2vec2-base-960h")
    ap.add_argument("--layers", default="1-12", help="1-indexed, e.g. 1-12 or 3,6,9")
    ap.add_argument("--eps", type=float, default=0.004)
    ap.add_argument("--alpha", type=float, default=0.0002)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--stft_weight", type=float, default=5.0)
    args = ap.parse_args()
    if "-" in args.layers:
        lo, hi = map(int, args.layers.split("-"))
        layers = list(range(lo, hi + 1))
    else:
        layers = [int(v) for v in args.layers.split(",")]

    enc = Encoder(args.wav2vec, torch.device("cuda"))
    for job in json.load(open(args.jobs)):
        if os.path.exists(job["out"]):
            print("skip", job["out"])
            continue
        rec = protect(enc, job, layers, args.eps, args.alpha, args.steps, args.stft_weight)
        rec.update(eps=args.eps, alpha=args.alpha, steps=args.steps, stft_weight=args.stft_weight)
        with open(args.log, "a") as f:
            f.write(json.dumps(rec) + "\n")
        s, e = rec["start"], rec["end"]
        msg = f"{job['out']}: {rec['sec']}s snr={rec['snr_db']:.1f}dB clean-cos {np.mean(e['cos_to_clean_frame']):.3f}"
        if "cos_to_target_frame" in e:
            msg += (f" | target-cos {np.mean(s['cos_to_target_frame']):.3f} -> "
                    f"{np.mean(e['cos_to_target_frame']):.3f}")
        print(msg, flush=True)


if __name__ == "__main__":
    main()

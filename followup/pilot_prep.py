"""Study 1 local pilot: build clip folders and synthetic sustained-phoneme targets.

For each clip id this writes <out>/<id>/:
  portrait.png    first video frame resized to 512x512
  clean.wav       mono 16 kHz, first --seconds of the TH1KH audio
  target_a.wav    sustained /a/ (open), same length, RMS-matched to the speech
  target_m.wav    sustained /m/ (lips closed, hummed), same length
  target_schwa.wav  neutral vowel control

The targets are formant-synthesized stand-ins. Real recordings of /a/ and /m/ are not
available yet, and these will be replaced once someone records them.
  - Vowels use a Klatt-style cascade of 2-pole resonators driven by a sawtooth source
    with vibrato and jitter.
  - /m/ is a nasal murmur: a strong low pole, a labial antiresonance near 1 kHz,
    and a low-pass filter.
"""
import argparse
import json
import os

import cv2
import numpy as np
import soundfile as sf
from scipy.signal import butter, lfilter

SR = 16000

FORMANTS = {
    # (frequencies Hz, bandwidths Hz) for an adult male voice
    "a": ([730, 1090, 2440, 3400, 4500], [90, 110, 170, 250, 300]),
    "schwa": ([500, 1500, 2500, 3500, 4500], [80, 100, 150, 250, 300]),
    "m": ([270, 1270, 2130, 3400], [70, 200, 200, 400]),
}


def resonator(x, f, bw):
    """Klatt 2-pole resonator with unity gain at DC."""
    T = 1.0 / SR
    c = -np.exp(-2 * np.pi * bw * T)
    b = 2 * np.exp(-np.pi * bw * T) * np.cos(2 * np.pi * f * T)
    a = 1 - b - c
    return lfilter([a], [1, -b, -c], x)


def antiresonator(x, f, bw):
    """Inverse of resonator(): a 2-zero notch."""
    T = 1.0 / SR
    c = -np.exp(-2 * np.pi * bw * T)
    b = 2 * np.exp(-np.pi * bw * T) * np.cos(2 * np.pi * f * T)
    a = 1 - b - c
    return lfilter([1 / a, -b / a, -c / a], [1], x)


def synth(phone, n, rng, f0=120.0):
    t = np.arange(n) / SR
    vib = 1 + 0.015 * np.sin(2 * np.pi * 4.5 * t + rng.uniform(0, 2 * np.pi))
    drift = np.cumsum(rng.standard_normal(n)) / np.sqrt(n) * 0.01  # slow random F0 drift
    f0_t = f0 * vib * (1 + drift)
    phase = np.cumsum(f0_t) / SR
    src = 2 * (phase % 1.0) - 1  # sawtooth, about -6 dB/oct
    src = src + 0.01 * rng.standard_normal(n)  # aspiration
    y = src
    freqs, bws = FORMANTS[phone]
    for f, bw in zip(freqs, bws):
        y = resonator(y, f, bw)
    if phone == "m":
        y = antiresonator(y, 1000, 200)
        bb, aa = butter(4, 1800 / (SR / 2))
        y = lfilter(bb, aa, y)
    fade = int(0.03 * SR)
    env = np.ones(n)
    env[:fade] = np.linspace(0, 1, fade)
    env[-fade:] = np.linspace(1, 0, fade)
    return y * env


def active_rms(x, frame=400):
    """RMS over the louder half of 25 ms frames, which ignores silences."""
    k = len(x) // frame
    fr = x[: k * frame].reshape(k, frame)
    r = np.sqrt((fr ** 2).mean(1) + 1e-12)
    return float(np.sqrt(np.mean(np.sort(r)[k // 2:] ** 2)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_dir", required=True, help="dir with audios/<id>.wav and videos/<id>.mp4")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--ids", nargs="+", required=True)
    ap.add_argument("--seconds", type=float, default=5.0)
    args = ap.parse_args()

    meta = {}
    for i, cid in enumerate(args.ids):
        d = os.path.join(args.out_dir, cid)
        os.makedirs(d, exist_ok=True)
        x, sr = sf.read(os.path.join(args.raw_dir, "audios", f"{cid}.wav"), always_2d=True)
        assert sr == SR, sr
        x = x.mean(1)[: int(args.seconds * SR)].astype(np.float32)
        sf.write(os.path.join(d, "clean.wav"), x, SR, subtype="FLOAT")

        cap = cv2.VideoCapture(os.path.join(args.raw_dir, "videos", f"{cid}.mp4"))
        ok, frame = cap.read()
        cap.release()
        assert ok, cid
        frame = cv2.resize(frame, (512, 512), interpolation=cv2.INTER_LANCZOS4)
        cv2.imwrite(os.path.join(d, "portrait.png"), frame)

        rms = active_rms(x)
        for phone in ("a", "m", "schwa"):
            rng = np.random.default_rng(1000 * i + {"a": 1, "m": 2, "schwa": 3}[phone])
            y = synth(phone, len(x), rng)
            y = y / (active_rms(y) + 1e-12) * rms
            sf.write(os.path.join(d, f"target_{phone}.wav"), y.astype(np.float32), SR, subtype="FLOAT")
        meta[cid] = {"seconds": len(x) / SR, "speech_active_rms": rms, "peak": float(np.abs(x).max())}
        print(cid, meta[cid], flush=True)
    with open(os.path.join(args.out_dir, "prep_meta.json"), "w") as f:
        json.dump(meta, f, indent=1)


if __name__ == "__main__":
    main()

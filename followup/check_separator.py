"""How much of the encoder-space pull toward the target survives Hallo's vocal separator?

At render time Hallo runs Kim_Vocal_2 on the driving audio before wav2vec. The protection never
saw this step. For each protected clip, this compares frame-wise cosine to the target features
in four cases:
  clean, before separation    | clean, after separation
  protected, before separation | protected, after separation
The separated files come from the render cache: <cache>/audio_preprocess/<name>_(Vocals)_Kim_Vocal_2-16k.wav

Run from the hallo repo root:
  python check_separator.py --pilot ../pilot --ids 0072 0031 0063 --phones a m schwa
"""
import argparse
import os

import numpy as np
import torch

from protect_art import Encoder, framewise_cos


def sep_path(cache, name):
    return os.path.join(cache, "audio_preprocess", f"{name}_(Vocals)_Kim_Vocal_2-16k.wav")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", required=True)
    ap.add_argument("--ids", nargs="+", required=True)
    ap.add_argument("--phones", nargs="+", default=["a", "m", "schwa"])
    ap.add_argument("--wav2vec", default="./pretrained_models/wav2vec/wav2vec2-base-960h")
    args = ap.parse_args()
    enc = Encoder(args.wav2vec, torch.device("cuda"))
    cache = os.path.join(args.pilot, "cache")
    rin = os.path.join(args.pilot, "render_in")

    def feats(path, seq_len=None):
        _, x, n = enc.load(path)
        with torch.no_grad():
            return enc.feats(x, seq_len or n), (seq_len or n)

    print("clip  target | cos to target per frame, mean over layers 5-12 (all 12 in brackets)")
    for c in args.ids:
        z_c, n = feats(os.path.join(rin, f"{c}_clean.wav"))
        sc = sep_path(cache, f"{c}_clean")
        z_cs = feats(sc, n)[0] if os.path.exists(sc) else None
        for ph in args.phones:
            z_a, _ = feats(os.path.join(args.pilot, "data", c, f"target_{ph}.wav"), n)
            z_p, _ = feats(os.path.join(rin, f"{c}_art_{ph}.wav"), n)
            sp = sep_path(cache, f"{c}_art_{ph}")
            z_ps = feats(sp, n)[0] if os.path.exists(sp) else None

            def fmt(z):
                if z is None:
                    return "   n/a        "
                m = min(z.shape[1], z_a.shape[1])
                cos = framewise_cos(z[:, :m], z_a[:, :m]).mean(1).cpu().numpy()
                return f"{cos[4:].mean():.3f} [{cos.mean():.3f}]"
            print(f"{c}  /{ph}/  clean {fmt(z_c)} -> sep {fmt(z_cs)} | protected {fmt(z_p)} -> sep {fmt(z_ps)}",
                  flush=True)


if __name__ == "__main__":
    main()

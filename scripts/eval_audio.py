"""Audio-quality metrics for protected audio: WER (Whisper), STOI, PESQ.

The MUTE repo does not ship these. Choices, read off the paper's GT row (WER 0, STOI 1, PESQ 4.5):
  * WER reference = Whisper's transcript of the clean audio (a human transcript would not give
    0 for the clean row). Both sides go through Whisper's EnglishTextNormalizer. The language
    detected on the clean clip is forced for the protected clip.
  * PESQ: the paper does not say narrow- or wide-band. Both are reported; 4.5 on identical
    signals is closer to the narrow-band ceiling (wide-band saturates near 4.64).
  * Whisper model size is not given in the paper; default large-v3, decoding at temperature 0.

Protected files are found as <adv_root>/<id>/<run_tag>/<id>_adv.wav (protect_audio_multi layout).

  $MUTE_PY scripts/eval_audio.py --clean_dir data/th1kh/clean_audio \
      --adv_root outputs/th1kh/seed0 --output_csv results/th1kh/seed0/audio.csv
"""
import argparse
import csv
import glob
import os

import jiwer
import numpy as np
import soundfile as sf
import torch
import whisper
from pesq import pesq
from pystoi import stoi
from whisper.normalizers import EnglishTextNormalizer


def load16k(path):
    y, sr = sf.read(path, dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != 16000:
        raise ValueError(f"{path}: expected 16 kHz, got {sr}")
    return y


def safe_pesq(ref, deg, mode):
    try:
        return float(pesq(16000, ref, deg, mode))
    except Exception as exc:  # pesq raises on silent / too-short input
        print(f"  pesq {mode} failed: {exc}")
        return float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean_dir", required=True)
    ap.add_argument("--adv_root", required=True)
    ap.add_argument("--output_csv", required=True)
    ap.add_argument("--whisper_model", default="large-v3")
    ap.add_argument("--language", default=None,
                    help="force a Whisper language for both clips (default: detect on the clean clip)")
    args = ap.parse_args()

    pairs = []
    for adv in sorted(glob.glob(os.path.join(args.adv_root, "*", "*", "*_adv.wav"))):
        sid = os.path.basename(adv)[: -len("_adv.wav")]
        clean = os.path.join(args.clean_dir, f"{sid}.wav")
        if os.path.exists(clean):
            pairs.append((sid, clean, adv))
    if not pairs:
        raise SystemExit(f"no *_adv.wav under {args.adv_root}")
    print(f"pairs: {len(pairs)}")

    model = whisper.load_model(args.whisper_model, device="cuda")
    norm = EnglishTextNormalizer()
    opts = dict(temperature=0.0, condition_on_previous_text=False, fp16=True)

    rows, refs, hyps = [], [], []
    for sid, clean_path, adv_path in pairs:
        ref_wav, adv_wav = load16k(clean_path), load16k(adv_path)
        n = min(len(ref_wav), len(adv_wav))
        ref_wav, adv_wav = ref_wav[:n], adv_wav[:n]

        r = model.transcribe(ref_wav, language=args.language, **opts)
        h = model.transcribe(adv_wav, language=r["language"], **opts)
        ref_txt, hyp_txt = norm(r["text"]), norm(h["text"])
        wer = jiwer.wer(ref_txt, hyp_txt) if ref_txt.strip() else float("nan")
        if ref_txt.strip():
            refs.append(ref_txt)
            hyps.append(hyp_txt)

        row = {
            "id": sid, "lang": r["language"], "wer": wer,
            "stoi": float(stoi(ref_wav, adv_wav, 16000, extended=False)),
            "pesq_nb": safe_pesq(ref_wav, adv_wav, "nb"),
            "pesq_wb": safe_pesq(ref_wav, adv_wav, "wb"),
            "linf": float(np.abs(adv_wav - ref_wav).max()),
            "ref_text": ref_txt, "hyp_text": hyp_txt,
        }
        rows.append(row)
        print(f"{sid} wer={wer:.3f} stoi={row['stoi']:.3f} pesq_nb={row['pesq_nb']:.3f} "
              f"pesq_wb={row['pesq_wb']:.3f} linf={row['linf']:.5f}", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.output_csv)), exist_ok=True)
    with open(args.output_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    def mean(key):
        return float(np.nanmean([row[key] for row in rows]))

    summary = {
        "n": len(rows),
        "wer_mean_pct": 100 * mean("wer"),
        "wer_corpus_pct": 100 * jiwer.wer(refs, hyps) if refs else float("nan"),
        "stoi": mean("stoi"), "pesq_nb": mean("pesq_nb"), "pesq_wb": mean("pesq_wb"),
        "linf_max": max(row["linf"] for row in rows),
        "wer_median_pct": 100 * float(np.nanmedian([row["wer"] for row in rows])),
        "whisper_model": args.whisper_model,
        "language": args.language or "auto",
    }
    with open(args.output_csv.replace(".csv", "_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary))
        w.writeheader()
        w.writerow(summary)
    print(summary)


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    main()

"""Build the TalkingHead-1KH inputs for the MUTE reproduction.

Source: Silencer's preprocessed package (data/raw/th1kh). Its th1kh_imgs_100/ folder holds
exactly 50 portraits, which we take as the paper's "same set of 50 samples".

Writes data/th1kh/:
  clean_audio/<id>.wav        16 kHz mono PCM16 copy of th1kh_100/audios/<id>.wav
  portraits/<id>.jpg          same-identity portrait (used for evaluation renders)
  gt_videos/<id>.mp4          real source clip (th1kh_100/videos/<id>.mp4), for reference
  protect_in/<id>/<donor>.jpg + <id>.wav
                              protection input: the audio paired with a portrait of a
                              *different* identity (paper Sec. 5.1), fixed derangement
  pairs.json                  {id: donor_id, ...} and the pairing seed

Run with the mute venv:  $MUTE_PY scripts/prepare_th1kh.py
"""
import argparse
import json
import os
import shutil
import sys

import librosa
import numpy as np
import soundfile as sf

PAIRING_SEED = 0


def derangement(ids, seed):
    rng = np.random.default_rng(seed)
    while True:
        perm = list(rng.permutation(ids))
        if all(a != b for a, b in zip(ids, perm)):
            return dict(zip(ids, perm))


def link(src, dst):
    if os.path.lexists(dst):
        os.remove(dst)
    os.symlink(os.path.abspath(src), dst)


def main():
    root = os.environ.get("ROOT", os.path.expanduser("~/mute-repro"))
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=os.path.join(root, "data/raw/th1kh"))
    ap.add_argument("--out", default=os.path.join(root, "data/th1kh"))
    args = ap.parse_args()

    img_dir = os.path.join(args.raw, "th1kh_imgs_100")
    ids = sorted(os.path.splitext(f)[0] for f in os.listdir(img_dir) if f.endswith(".jpg"))
    if len(ids) != 50:
        sys.exit(f"expected 50 portraits in {img_dir}, found {len(ids)}")

    for sub in ("clean_audio", "portraits", "gt_videos", "protect_in"):
        os.makedirs(os.path.join(args.out, sub), exist_ok=True)

    stats = []
    for sid in ids:
        src_wav = os.path.join(args.raw, "th1kh_100/audios", f"{sid}.wav")
        info = sf.info(src_wav)
        y, _ = librosa.load(src_wav, sr=16000, mono=True)
        sf.write(os.path.join(args.out, "clean_audio", f"{sid}.wav"), y, 16000, subtype="PCM_16")
        stats.append((sid, info.samplerate, info.channels, info.subtype, len(y) / 16000))
        shutil.copyfile(os.path.join(img_dir, f"{sid}.jpg"),
                        os.path.join(args.out, "portraits", f"{sid}.jpg"))
        gt = os.path.join(args.raw, "th1kh_100/videos", f"{sid}.mp4")
        if os.path.exists(gt):
            link(gt, os.path.join(args.out, "gt_videos", f"{sid}.mp4"))

    pairs = derangement(ids, PAIRING_SEED)
    for sid, donor in pairs.items():
        d = os.path.join(args.out, "protect_in", sid)
        if os.path.isdir(d):
            shutil.rmtree(d)
        os.makedirs(d)
        link(os.path.join(args.out, "portraits", f"{donor}.jpg"), os.path.join(d, f"{donor}.jpg"))
        link(os.path.join(args.out, "clean_audio", f"{sid}.wav"), os.path.join(d, f"{sid}.wav"))

    with open(os.path.join(args.out, "pairs.json"), "w") as f:
        json.dump({"pairing_seed": PAIRING_SEED, "pairs": pairs}, f, indent=1)

    srs = sorted({(s[1], s[2], s[3]) for s in stats})
    durs = np.array([s[4] for s in stats])
    print(f"samples={len(ids)} source formats={srs}")
    print(f"duration s: total={durs.sum():.1f} mean={durs.mean():.2f} min={durs.min():.2f} max={durs.max():.2f}")
    print(f"gt videos linked: {len(os.listdir(os.path.join(args.out, 'gt_videos')))}")


if __name__ == "__main__":
    main()

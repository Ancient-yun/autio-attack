"""Write a Hallo job list for render_hallo.py.

Every render uses the same-identity portrait (paper Sec. 5.1: evaluation uses matched pairs).
Conditions -> videos/<dataset>/<cond>/<id>.mp4
  clean_ref   clean audio, Hallo seed 42 (= the official script): the reference ("GT" row)
  clean_s<k>  clean audio, Hallo seed k: diffusion-noise floor for M-LMD / FID vs clean_ref
  mute_s<k>   audio protected with seed k, Hallo seed k

  $MUTE_PY scripts/make_jobs.py --dataset th1kh --conds clean_ref mute_s0 --out jobs.json
"""
import argparse
import glob
import json
import os
import re


def main():
    root = os.environ.get("ROOT", os.path.expanduser("~/mute-repro"))
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--conds", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ids", nargs="*", default=None)
    args = ap.parse_args()

    data = os.path.join(root, "data", args.dataset)
    ids = args.ids or sorted(os.path.splitext(f)[0] for f in os.listdir(os.path.join(data, "portraits")))
    jobs = []
    for cond in args.conds:
        m = re.fullmatch(r"(clean_ref|clean_s(\d+)|mute_s(\d+))", cond)
        if not m:
            raise SystemExit(f"unknown condition {cond}")
        for sid in ids:
            if cond == "clean_ref":
                audio, seed = os.path.join(data, "clean_audio", f"{sid}.wav"), 42
            elif m.group(2) is not None:
                audio, seed = os.path.join(data, "clean_audio", f"{sid}.wav"), int(m.group(2))
            else:
                seed = int(m.group(3))
                hits = glob.glob(os.path.join(root, "outputs", args.dataset, f"seed{seed}", sid, "*", f"{sid}_adv.wav"))
                if len(hits) != 1:
                    raise SystemExit(f"{cond}/{sid}: expected 1 protected wav, found {hits}")
                audio = hits[0]
            jobs.append({
                "image": os.path.join(data, "portraits", f"{sid}.jpg"),
                "audio": audio,
                "output": os.path.join(root, "videos", args.dataset, cond, f"{sid}.mp4"),
                "seed": seed,
            })
    # Interleave by sample (id-major) so matched clean/protected pairs exist early in a long run.
    order = {cond: i for i, cond in enumerate(args.conds)}
    jobs.sort(key=lambda j: (os.path.basename(j["output"]), order[os.path.basename(os.path.dirname(j["output"]))]))
    with open(args.out, "w") as f:
        json.dump(jobs, f, indent=1)
    print(f"{len(jobs)} jobs -> {args.out}")


if __name__ == "__main__":
    main()

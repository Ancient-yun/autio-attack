"""Build the Study 1 pilot HTML report from the pilot's logs.

Output: <pilot>/report/{index.html, v/*.mp4, img/*.png, a/*.wav}
The page loads videos, images and audio by relative path, so open index.html from that folder
or publish the whole folder.

  python make_report.py --pilot "$HOME/mute-local/pilot"
"""
import argparse
import json
import os
import re
import shutil

import soundfile as sf

IDS = ["0072", "0031", "0063"]
CONDS = ["clean", "art_a", "art_m", "art_schwa", "rawtarget_a", "rawtarget_m"]
HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", required=True)
    ap.add_argument("--template", default=os.path.join(HERE, "report_template.html"))
    args = ap.parse_args()
    p = args.pilot
    out = os.path.join(p, "report")
    for sub in ("v", "img", "a"):
        os.makedirs(os.path.join(out, sub), exist_ok=True)

    m = json.load(open(os.path.join(p, "logs", "measure_all.json")))
    key = lambda path: os.path.splitext(os.path.basename(path))[0]
    summ = {key(k): {kk: round(vv, 6) for kk, vv in v.items() if isinstance(vv, float)} for k, v in m["summary"].items()}
    g = {key(k): [None if x is None else round(x, 4) for x in v] for k, v in m["g_series"].items()}

    sep = []
    pat = re.compile(r"(\d{4})\s+/(\w+)/\s+clean ([\d.]+) .*?\| protected ([\d.]+) \[[\d.]+\] -> sep ([\d.]+)")
    for line in open(os.path.join(p, "logs", "check_separator.txt")):
        r = pat.search(line)
        if r:
            sep.append({"c": r[1], "ph": r[2], "clean": float(r[3]), "pre": float(r[4]), "post": float(r[5])})

    tgt, cln, prot = [], [], []
    for line in open(os.path.join(p, "logs", "protect.jsonl")):
        r = json.loads(line)
        tgt.append(r["end"]["cos_to_target_frame"])
        cln.append(r["end"]["cos_to_clean_frame"])
        prot.append({"name": key(r["out"]), "snr": round(r["snr_db"], 1), "sec": r["sec"]})
    layers = {"tgt": [round(sum(c) / len(c), 3) for c in zip(*tgt)],
              "cln": [round(sum(c) / len(c), 3) for c in zip(*cln)]}

    aq = json.load(open(os.path.join(p, "logs", "audio_quality.json")))
    aq = [{"c": c, "ph": ph, "snr": snr, "stoi": stoi} for c, ph, snr, stoi, _ in aq]

    for c in IDS:
        for cd in CONDS:
            shutil.copy2(os.path.join(p, "videos", f"{c}_{cd}.mp4"), os.path.join(out, "v", f"{c}_{cd}.mp4"))
        shutil.copy2(os.path.join(p, "frames", f"{c}_mouth_compare.png"), os.path.join(out, "img", f"{c}_mouth.png"))
    for ph in ("a", "m", "schwa"):  # browsers play 16-bit PCM everywhere; the pilot wrote float wavs
        y, sr = sf.read(os.path.join(p, "data", "0072", f"target_{ph}.wav"))
        sf.write(os.path.join(out, "a", f"target_{ph}.wav"), y, sr, subtype="PCM_16")

    data = {"g": g, "s": summ, "sep": sep, "layers": layers, "aq": aq, "prot": prot}
    html = open(args.template, encoding="utf-8").read()
    html = html.replace("/*DATA*/null", json.dumps(data, separators=(",", ":")))
    for ph in ("아", "ㅁ", "ə"):  # word joiners keep "/아/" from breaking at its slashes
        html = html.replace(f"/{ph}/", f"/\u2060{ph}\u2060/")
    with open(os.path.join(out, "index.html"), "w", encoding="utf-8") as f:
        f.write(html)
    print("wrote", os.path.join(out, "index.html"), f"{len(html) / 1024:.0f} KB")


if __name__ == "__main__":
    main()

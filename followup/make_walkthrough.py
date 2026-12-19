"""Build the Korean, offline guide to the completed three-clip Hallo pilot.

  python followup/make_walkthrough.py --pilot "$HOME/mute-local/pilot"

The text discusses this particular pilot. Check it again before changing the data.
"""
import argparse
import base64
import io
import json
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np
import soundfile as sf


CLIPS = ("0072", "0031", "0063")
CONDITIONS = ("clean", "art_a", "art_m", "art_schwa", "rawtarget_a", "rawtarget_m")
POSTER_FRAME = 35
FPS = 25


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_log(path, key):
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        rows[Path(row[key]).stem] = row
    return rows


def uri(kind, blob):
    return f"data:{kind};base64," + base64.b64encode(blob).decode("ascii")


def poster(ffmpeg, video):
    # Still from exactly the same instant as the initial chart cursor.
    return subprocess.check_output([
        str(ffmpeg), "-v", "error", "-ss", str(POSTER_FRAME / FPS), "-i", str(video),
        "-frames:v", "1", "-q:v", "3", "-c:v", "mjpeg", "-f", "image2pipe", "-",
    ])


def listening_example(pilot):
    paths = {c: pilot / "render_in" / f"0072_{c}.wav" for c in CONDITIONS}
    paths["rawtarget_schwa"] = pilot / "data" / "0072" / "target_schwa.wav"
    result = {}
    for key, path in paths.items():
        x, rate = sf.read(path)
        if rate != 16000 or x.shape != (80000,):
            raise ValueError(f"Expected five seconds of 16 kHz mono audio in {path}")
        stream = io.BytesIO()
        sf.write(stream, x, rate, format="WAV", subtype="PCM_16")
        peaks = np.abs(x).reshape(160, -1).max(axis=1)
        result[key] = {"audio": uri("audio/wav", stream.getvalue()),
                       "peaks": peaks.round(5).tolist()}
    return result


def get_results(pilot):
    logs = pilot / "logs"
    measurements = read(logs / "measure_all.json")
    rendered = read_log(logs / "render.jsonl", "output")
    protection = read_log(logs / "protect.jsonl", "out")
    quality = {f"{c}_art_{ph}": (snr, stoi)
               for c, ph, snr, stoi, _ in read(logs / "audio_quality.json")}
    separator = {}
    for line in (logs / "check_separator.txt").read_text(encoding="utf-8").splitlines():
        match = re.search(r"^(\d+)\s+/(\w+)/.*?protected ([\d.]+) \[[\d.]+\] -> sep ([\d.]+)", line)
        if match:
            separator[f"{match[1]}_art_{match[2]}"] = [float(match[3]), float(match[4])]
    results = {}
    for path, summary in measurements["summary"].items():
        key = Path(path).stem
        g = np.array(measurements["g_series"][path])
        if (rendered[key]["seed"] != 42 or g.shape != (125,) or not np.isfinite(g).all()
                or not np.isclose(g.mean(), summary["g_mean"])
                or not np.isclose(np.abs(np.diff(g)).mean(), summary["g_motion"])):
            raise ValueError(f"Unexpected video measurements for {key}")
        item = {"g": g.round(6).tolist(), "mean": summary["g_mean"], "motion": summary["g_motion"]}
        if key in protection:
            rec = protection[key]
            expected = {"mode": "art", "layers": list(range(1, 13)), "steps": 200,
                        "stft_weight": 5, "eps": 0.004, "alpha": 0.0002, "seq_len": 125}
            if any(rec[k] != value for k, value in expected.items()):
                raise ValueError(f"Check the experiment settings for {key}")
            item["similarity"] = [round(float(np.mean(rec[k]["cos_to_target_frame"])), 6)
                                  for k in ("start", "end")]
            item["pre"], item["post"] = separator[key]
            item["snr"], item["stoi"] = quality[key]
        results[key] = item
    if set(results) != {f"{c}_{k}" for c in CLIPS for k in CONDITIONS} or len(protection) != 9:
        raise ValueError("Expected 18 measured videos and nine modified audio files.")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--ffmpeg", type=Path)
    args = parser.parse_args()
    pilot = args.pilot.resolve()
    local = pilot.parent / "tools" / "ffmpeg.exe"
    ffmpeg = args.ffmpeg or (local if local.exists() else shutil.which("ffmpeg"))
    if not ffmpeg:
        parser.error("Please supply --ffmpeg with the path to ffmpeg.")
    out = args.out or pilot / "study1-explained.html"
    results = get_results(pilot)
    data = {"clips": CLIPS, "results": results, "sounds": listening_example(pilot),
            "frame": POSTER_FRAME, "fps": FPS, "posters": {}, "videos": {}}
    for key in results:
        path = pilot / "videos" / (key + ".mp4")
        data["posters"][key] = uri("image/jpeg", poster(ffmpeg, path))
        data["videos"][key] = uri("video/mp4", path.read_bytes())
    template = Path(__file__).with_name("walkthrough.html").read_text(encoding="utf-8")
    for phone in ("아", "ㅁ", "ə"):
        template = template.replace(f"/{phone}/", f"/\u2060{phone}\u2060/")
    html = template.replace("/*PILOT_DATA*/null", json.dumps(data, separators=(",", ":")))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    print(f"Wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()

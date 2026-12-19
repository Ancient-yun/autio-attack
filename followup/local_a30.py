"""Prepare and measure the /a/-only extension of the local TH1KH pilot.

Run with the local Hallo environment. Inputs in study1-a30/raw are the DEV
audio/video pairs. eligibility.json lists first-frame face counts, eye distances,
source resolution and CLIP-IQA. Keep the pilot IDs first to preserve target seeds.
"""
import argparse
import csv
from datetime import datetime, timedelta
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import cv2
import numpy as np
import soundfile as sf

from pilot_prep import SR, active_rms, synth


PILOT = ("0072", "0031", "0063")
FPS = 25
HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def prepare(base):
    previous = base.parent / "pilot"
    raw = base / "raw"
    eligible = [r for r in read(base / "eligibility.json")
                if min(r["h"], r["w"]) >= 224 and r["faces"] == 1 and r["eyes"] >= 24]
    eligible.sort(key=lambda r: (-min(r["h"], r["w"]), -r["clipiqa"], r["clip"]))
    ids = list(PILOT) + [r["clip"] for r in eligible if r["clip"] not in PILOT][:27]
    if len(set(ids)) != 30 or not set(ids).issubset({r["clip"] for r in eligible}):
        raise ValueError("Need the three original pilots and 27 eligible DEV clips")
    for folder in ("logs", "cache", "render_in", "videos", "data"):
        (base / folder).mkdir(exist_ok=True)
    jobs, renders, manifest, audio_map = [], [], [], {}
    inputs = base / "render_in"
    for index, cid in enumerate(ids):
        speech, sr = sf.read(raw / "audios" / f"{cid}.wav", always_2d=True)
        if sr != SR:
            raise ValueError(f"{cid}: {sr} Hz")
        # Use all complete 40 ms frames, with no silence appended to short clips.
        n = min(len(speech), 5 * SR) // (SR // FPS) * (SR // FPS)
        x = speech[:n].mean(axis=1).astype(np.float32)
        folder = base / "data" / cid
        folder.mkdir(exist_ok=True)
        clean = inputs / f"{cid}_clean.wav"
        attacked = inputs / f"{cid}_art_a.wav"
        target = folder / "target_a.wav"
        portrait = inputs / f"{cid}.png"
        cap = cv2.VideoCapture(str(raw / "videos" / f"{cid}.mp4"))
        ok, img = cap.read()
        cap.release()
        if not ok:
            raise ValueError(f"{cid}: cannot read video")
        img = cv2.resize(img, (512, 512), interpolation=cv2.INTER_LANCZOS4)
        seed = 1000 * index + 1
        y = synth("a", n, np.random.default_rng(seed))
        y = (y / (active_rms(y) + 1e-12) * active_rms(x)).astype(np.float32)
        if cid in PILOT:
            old = previous / "render_in"
            if not (np.array_equal(x, sf.read(old / clean.name)[0])
                    and np.array_equal(y, sf.read(previous / "data" / cid / target.name)[0])
                    and np.array_equal(img, cv2.imread(str(old / portrait.name)))):
                raise ValueError(f"Pilot inputs do not match for {cid}")
            shutil.copy2(old / attacked.name, attacked)
        sf.write(clean, x, SR, subtype="FLOAT")
        sf.write(target, y, SR, subtype="FLOAT")
        if not cv2.imwrite(str(portrait), img):
            raise OSError(portrait)
        jobs.append(dict(audio=clean.as_posix(), out=attacked.as_posix(), mode="art",
                         target=target.as_posix(), seed=0))
        for wav in (clean, attacked):
            video = base / "videos" / (wav.stem + ".mp4")
            if cid in PILOT:
                shutil.copy2(previous / "videos" / video.name, video)
            renders.append(dict(image=portrait.as_posix(), audio=wav.as_posix(),
                                output=video.as_posix(), seed=42))
            audio_map[video.as_posix()] = clean.as_posix()
        manifest.append(dict(id=cid, seconds=n / SR, frames=n * FPS // SR, target_seed=seed,
                             reused=cid in PILOT))
    save(base / "jobs_protect.json", jobs)
    save(base / "jobs_render.json", renders)
    save(base / "clean_audio_map.json", audio_map)
    save(base / "manifest.json", manifest)
    blocks = sum(2 * math.ceil(m["frames"] / 16) for m in manifest if not m["reused"])
    print("Clips:", len(ids), "new segments:", blocks, "projected render hours:",
          round(blocks * 433.68 / 8 / 3600, 2))


def audio_metrics(base):
    from pystoi import stoi

    metrics = {}
    for job in read(base / "jobs_protect.json"):
        clean, sr = sf.read(job["audio"])
        art, sr2 = sf.read(job["out"])
        cid = Path(job["audio"]).stem.split("_")[0]
        if sr != SR or sr != sr2 or clean.shape != art.shape or not np.isfinite(art).all():
            raise ValueError(f"{cid}: waveform format mismatch")
        delta = art - clean
        peak = float(np.abs(delta).max())
        if not 0 < peak <= 0.004001:
            raise ValueError(f"{cid}: unexpected perturbation {peak}")
        metrics[cid] = dict(peak=peak, snr_db=float(10 * np.log10(clean @ clean / (delta @ delta))),
                            stoi=float(stoi(clean, art, sr)))
    save(base / "logs" / "audio_quality.json", metrics)
    return metrics


def status(base, message):
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S}  {message}"
    if sys.stdout is not None:
        print(line, flush=True)
    with (base / "logs" / "progress.log").open("a", encoding="utf-8") as log:
        print(line, file=log)
    (base / "progress.txt").write_text(line + "\n", encoding="utf-8-sig")


def render_batch(base, jobs):
    """The renderer commits each completed MP4 by atomic rename. Resume only missing jobs."""
    logs = base / "logs"
    root = base.parent
    hallo = root / "hallo"
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1",
               PYTHONPATH=str(hallo), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    env["PATH"] = str(root / "tools") + os.pathsep + env["PATH"]
    jobs_file = base / "jobs_render.json"
    cmd = [sys.executable, str(HERE.parent / "scripts" / "render_hallo.py"),
           "--jobs", str(jobs_file), "--log", str(logs / "render.jsonl"),
           "--save_path", str(base / "cache")]
    # One restart also covers transient file locks and GPU allocation failures.
    for attempt in range(2):
        if all(Path(j["output"]).exists() for j in jobs):
            return
        with (logs / "render.log").open("ab") as stream:
            stream.write(f"\n=== {datetime.now().isoformat()} render attempt {attempt + 1} ===\n".encode())
            stream.flush()
            with subprocess.Popen(cmd, cwd=hallo, env=env, stdout=stream,
                                  stderr=subprocess.STDOUT,
                                  creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as proc:
                last = -1
                heartbeat = 0
                while True:
                    missing = [j for j in jobs if not Path(j["output"]).exists()]
                    if len(missing) != last and missing:
                        last = len(missing)
                        seconds_per_block = 433.68 / 8
                        timing = logs / "render.jsonl"
                        if timing.exists():
                            rows = [json.loads(line) for line in timing.read_text().splitlines()
                                    if line.endswith("}")]
                            if rows:
                                seconds_per_block = sum(r["sec"] for r in rows) / sum(r["clips"] for r in rows)
                        blocks = sum(math.ceil(sf.info(j["audio"]).frames / (16 * SR // FPS))
                                     for j in missing)
                        eta = datetime.now() + timedelta(seconds=seconds_per_block * blocks)
                        heartbeat = 0
                    if missing and time.monotonic() >= heartbeat:
                        updated = datetime.fromtimestamp((logs / "render.log").stat().st_mtime)
                        status(base, f"영상 {len(jobs)-last}/{len(jobs)}개 (기존 6개 포함), "
                                     f"현재 {Path(missing[0]['output']).stem}, 렌더 종료 예상 {eta:%m-%d %H:%M}, "
                                     f"렌더 로그 갱신 {updated:%H:%M:%S}")
                        heartbeat = time.monotonic() + 30
                    try:
                        proc.wait(timeout=10)
                        break
                    except subprocess.TimeoutExpired:
                        pass
        if proc.returncode == 0:
            break
        if not attempt:
            status(base, "렌더 오류. 저장된 영상은 유지하고 남은 작업을 한 번 재시도합니다.")
    if any(not Path(j["output"]).is_file() for j in jobs):
        raise RuntimeError("Incomplete render queue. See logs/render.log")


def measure(base, jobs, quality):
    logs = base / "logs"
    model = base.parent / "hallo/pretrained_models/face_analysis/models/face_landmarker_v2_with_blendshapes.task"
    cmd = [sys.executable, str(HERE / "measure_hold.py"), "--videos",
           *(j["output"] for j in jobs), "--clean_audio_map", str(base / "clean_audio_map.json"),
           "--model", str(model), "--out", str(logs / "measure_all.json")]
    with (logs / "measure.log").open("wb") as stream:
        subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT, check=True,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    summary = {Path(k).stem: v for k, v in read(logs / "measure_all.json")["summary"].items()}
    rows = []
    for item in read(base / "manifest.json"):
        c = item["id"]
        clean, art = summary[c + "_clean"], summary[c + "_art_a"]
        valid = (clean["frames"] == art["frames"] == item["frames"]
                 and min(clean["face_found"], art["face_found"]) >= 0.95
                 and clean["g_motion"] > 0)
        rows.append(dict(**item, **quality[c], clean_frames=clean["frames"], art_frames=art["frames"],
                         clean_found=clean["face_found"], art_found=art["face_found"],
                         clean_gap=clean["g_mean"], art_gap=art["g_mean"],
                         delta_gap=art["g_mean"] - clean["g_mean"],
                         clean_motion=clean["g_motion"], art_motion=art["g_motion"],
                         motion_drop_pct=100 * (1 - art["g_motion"] / clean["g_motion"]) if valid else None,
                         valid=valid))
    with (base / "paired.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    valid = [r for r in rows if r["valid"]]
    if not valid:
        raise ValueError("No valid paired measurements")
    save(base / "summary.json", dict(
        clips=len(rows), valid_pairs=len(valid), flagged=[r["id"] for r in rows if not r["valid"]],
        mean_delta_gap=float(np.mean([r["delta_gap"] for r in valid])),
        median_motion_drop_pct=float(np.median([r["motion_drop_pct"] for r in valid])),
        more_open=sum(r["delta_gap"] > 0 for r in valid),
        less_movement=sum(r["motion_drop_pct"] > 0 for r in valid),
        both_directions=sum(r["delta_gap"] > 0 and r["motion_drop_pct"] > 0 for r in valid)))
    status(base, f"영상 {len(jobs)}개 측정 완료. 비교 가능 {len(valid)}/{len(rows)}쌍. paired.csv, summary.json")


def run(base):
    jobs = read(base / "jobs_render.json")
    if len({j["output"] for j in jobs}) != 60:
        raise ValueError("Expected 60 distinct outputs")
    status(base, "원음과 /아/ 공격음 30쌍의 길이, 잡음 한도, STOI, SNR 확인 중")
    quality = audio_metrics(base)
    render_batch(base, jobs)
    status(base, "영상 60개 렌더 완료. 입 벌림 및 움직임 측정 중")
    measure(base, jobs, quality)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("--stage", choices=("prepare", "run"), required=True,
                        help="Run protect_art.py with jobs_protect.json between prepare and run")
    args = parser.parse_args()
    base = args.base.resolve()
    try:
        (prepare if args.stage == "prepare" else run)(base)
    except Exception as exc:
        if base.is_dir():
            status(base, f"오류로 중단. {exc}")
        raise

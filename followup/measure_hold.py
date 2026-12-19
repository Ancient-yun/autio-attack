"""Study 1: measure whether a rendered talking-head video holds one mouth shape.

For every frame, MediaPipe FaceLandmarker gives 478 landmarks and blendshapes. From them:
  g        inner-lip gap / outer-eye-corner distance = |p13 - p14| / |p33 - p263|
  jaw      the 'jawOpen' blendshape score (0..1)

Per video it reports:
  g_mean, g_std      level and spread of the lip gap over the clip
  g_motion           mean |g_t - g_{t-1}|, frame-to-frame mouth motion
  corr_env           Pearson correlation between g and the clean speech loudness envelope
                     (RMS per 40 ms video frame, best lag in -2..+2 frames). Speech-following
                     mouths have a clearly positive value; a held mouth is near 0.
  jaw_mean, jaw_std

Usage:
  python measure_hold.py --videos v1.mp4 v2.mp4 ... --clean_audio_map map.json \
      --model face_landmarker_v2_with_blendshapes.task --out results.json [--plot plot.png]
map.json maps each video path to the clean wav used for corr_env.
"""
import argparse
import json
import os

import cv2
import librosa
import mediapipe as mp
import numpy as np

FPS = 25


def track(video, model):
    opts = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=model),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        output_face_blendshapes=True,
        num_faces=1,
    )
    g, jaw = [], []
    with mp.tasks.vision.FaceLandmarker.create_from_options(opts) as lm:
        cap = cv2.VideoCapture(video)
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            h, w = frame.shape[:2]
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            res = lm.detect_for_video(img, int(i * 1000 / FPS))
            i += 1
            if not res.face_landmarks:
                g.append(np.nan)
                jaw.append(np.nan)
                continue
            p = np.array([[q.x * w, q.y * h] for q in res.face_landmarks[0]])
            g.append(np.linalg.norm(p[13] - p[14]) / np.linalg.norm(p[33] - p[263]))
            bs = {b.category_name: b.score for b in res.face_blendshapes[0]}
            jaw.append(bs.get("jawOpen", np.nan))
        cap.release()
    return np.array(g), np.array(jaw)


def envelope(wav, n):
    x, _ = librosa.load(wav, sr=16000)
    hop = 16000 // FPS
    k = min(n, len(x) // hop)
    r = np.sqrt((x[: k * hop].reshape(k, hop) ** 2).mean(1))
    return np.pad(r, (0, n - k), constant_values=np.nan)


def best_lag_corr(a, b, max_lag=2):
    best = np.nan
    for lag in range(-max_lag, max_lag + 1):
        x, y = (a[lag:], b[: len(b) - lag]) if lag >= 0 else (a[:lag], b[-lag:])
        m = ~(np.isnan(x) | np.isnan(y))
        if m.sum() > 10 and np.std(x[m]) > 0 and np.std(y[m]) > 0:
            c = float(np.corrcoef(x[m], y[m])[0, 1])
            best = c if np.isnan(best) else max(best, c)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", nargs="+", required=True)
    ap.add_argument("--clean_audio_map", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--plot", default=None)
    args = ap.parse_args()
    amap = json.load(open(args.clean_audio_map))

    res, series = {}, {}
    for v in args.videos:
        if not os.path.exists(v):
            print("missing", v)
            continue
        g, jaw = track(v, args.model)
        env = envelope(amap[v], len(g))
        res[v] = {
            "frames": int(len(g)), "face_found": float(np.mean(~np.isnan(g))),
            "g_mean": float(np.nanmean(g)), "g_std": float(np.nanstd(g)),
            "g_motion": float(np.nanmean(np.abs(np.diff(g)))),
            "corr_env": best_lag_corr(g, env),
            "jaw_mean": float(np.nanmean(jaw)), "jaw_std": float(np.nanstd(jaw)),
        }
        series[v] = g.tolist()
        print(os.path.basename(v), {k: round(x, 4) if isinstance(x, float) else x for k, x in res[v].items()},
              flush=True)
    json.dump({"summary": res, "g_series": series}, open(args.out, "w"), indent=1)

    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        clips = sorted({os.path.basename(v).split("_")[0] for v in series})
        fig, axes = plt.subplots(len(clips), 1, figsize=(10, 2.6 * len(clips)), squeeze=False)
        for ax, c in zip(axes[:, 0], clips):
            for v, g in series.items():
                name = os.path.basename(v)[:-4]
                if name.split("_")[0] == c:
                    ax.plot(np.arange(len(g)) / FPS, g, label=name[len(c) + 1:], lw=1.4)
            ax.set_title(f"clip {c}: lip gap g over time")
            ax.set_ylabel("g")
            ax.legend(fontsize=8, ncol=4, loc="upper right")
        axes[-1, 0].set_xlabel("seconds")
        fig.tight_layout()
        fig.savefig(args.plot, dpi=120)
        print("plot", args.plot)


if __name__ == "__main__":
    main()

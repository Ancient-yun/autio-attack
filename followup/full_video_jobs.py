"""Generate four balanced Hallo queues using original-length clips and verified baselines."""
import argparse
from pathlib import Path
import json

import soundfile as sf


def make_jobs(base, root):
    src = base / "inputs"
    manifest = json.loads((src / "manifest.json").read_text())
    ref = json.loads((base / "clean_ref/render_log.json").read_text())
    observed = json.loads((base / "clean_ref/measure.json").read_text())["summary"]
    observed = {Path(k).stem[:4]: v for k, v in observed.items()}
    flags = []
    assert set(observed) == set(ref)
    assert len(ref) == 50 and len(manifest) == 86
    todo, outputs = [], {}

    def resolve(path):
        assert path.is_file(), path
        return (root / path.relative_to(base)).as_posix()

    for row in manifest:
        cid = row["id"]
        clean = src / f"{cid}_clean.wav"
        portrait = base / "raw/portraits" / (cid + ".jpg") if cid in ref else src / (cid + ".png")
        for label in ("clean", "art_a", "art_m", "art_schwa"):
            if label == "clean":
                audio = clean
            elif label == "art_a":
                audio = base / "results/audio" / f"{cid}_{label}.wav"
            else:
                audio = base / "results/extra" / label[4:] / f"{cid}_{label}.wav"
            info = sf.info(audio)
            assert info.samplerate == 16000 and info.frames == row["samples"] and info.channels == 1
            if cid in ref and label == "clean":
                assert ref[cid]["seed"] == 42 and ref[cid]["clips"] == (row["frames"] + 15) // 16
                output = resolve(base / "clean_ref" / f"{cid}_clean.mp4")
                obs = observed[cid]
                if obs["frames"] != row["frames"] or obs["face_found"] < 0.95:
                    flags.append(dict(id=cid, expected=row["frames"], actual=obs["frames"],
                                      face_found=obs["face_found"]))
            else:
                output = (root / "videos" / f"{cid}_{label}.mp4").as_posix()
                todo.append(dict(image=resolve(portrait), audio=resolve(audio), output=output,
                                 seed=42, blocks=(row["frames"] + 15) // 16))
            assert output not in outputs
            outputs[output] = resolve(clean)
    assert len(todo) == 294 and len(outputs) == 344
    jobs = base / "queues"
    jobs.mkdir(exist_ok=True)
    queues = [[] for _ in range(4)]
    load = [0] * len(queues)
    for job in sorted(todo, key=lambda r: -r["blocks"]):
        idx = min(range(len(load)), key=lambda i: (load[i], len(queues[i])))
        queues[idx].append(job)
        load[idx] += job["blocks"]
    assert sum(load) == sum((r["frames"] + 15) // 16 for r in manifest) * 4 - sum(
        row["clips"] for row in ref.values())
    for i, queue in enumerate(queues):
        (jobs / f"gpu{i}.json").write_text(json.dumps(queue, indent=2))
    (jobs / "clean_audio_map.json").write_text(json.dumps(outputs, indent=2))
    plan = dict(total=len(outputs), reused=len(ref), remaining=len(todo),
                jobs=list(map(len, queues)), blocks=load, seed=42, root=root.as_posix(),
                reference_review=flags)
    (jobs / "plan.json").write_text(json.dumps(plan, indent=2))
    print(plan)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("--path-on-worker", type=Path)
    args = parser.parse_args()
    make_jobs(args.base.resolve(), args.path_on_worker or args.base.resolve())

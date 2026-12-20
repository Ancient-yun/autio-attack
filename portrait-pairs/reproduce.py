"""Reconstruct held-out and optimization portrait IDs using only the public manifest."""
import argparse
import csv
from hashlib import sha256
import io
from pathlib import Path
import re


HERE = Path(__file__).resolve().parent
MANIFEST = HERE.parent / "mig-eval50" / "clips.csv"
TABLE = HERE / "assignments.csv"
HEADER = ["audio", "eval_portrait", "mute_and_fb1", "fb2", "fb3", "fb4"]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def assignments(manifest=MANIFEST, verify_seed=False):
    with manifest.open(encoding="utf-8-sig", newline="") as handle:
        records = list(csv.DictReader(handle))
    rows = {item["clip"]: item for item in records}
    keys = sorted(rows)
    require(len(records) == len(rows) == 50 and all(re.fullmatch(r"[0-9]{4}", k) for k in keys),
            "Expected 50 unique four-digit clip IDs")
    first = {k: rows[k]["donor"] for k in keys}
    require(sorted(first.values()) == keys, "The first portraits must form a permutation")
    hashes = {k: rows[k]["eval_png_sha256"] for k in keys}
    require(len(set(hashes.values())) == len(keys), "Duplicated evaluation image")
    if verify_seed:
        import numpy as np
        rng = np.random.default_rng(0)
        while True:
            perm = list(rng.permutation(keys))
            if all(x != y for x, y in zip(keys, perm)):
                break
        require(first == dict(zip(keys, perm)), "Seed-0 permutation differs from the published manifest")
    result = {}
    for k in keys:
        row = rows[k]
        d = first[k]
        require(row["stage"] == "evaluation" and row["split"] == "eval", "Non-evaluation clip " + k)
        require(Path(row["eval_png"]).stem == k and Path(row["donor_png"]).stem == d,
                "Portrait filename mismatch " + k)
        require(k != d and row["donor_png_sha256"] == hashes[d], "Incorrect first portrait for " + k)
        remaining = [i for i in keys if i not in (k, d)]
        remaining.sort(key=lambda i: sha256(f"42/{k}/{i}".encode("ascii")).hexdigest())
        group = [d, *remaining[:3]]
        require(len({hashes[i] for i in [k, *group]}) == 5, "Repeated image for " + k)
        result[k] = group
    return result


def csv_text(groups):
    out = io.StringIO(newline="")
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(HEADER)
    for k, donors in sorted(groups.items()):
        writer.writerow([k + ".wav", k + ".png", *(d + ".png" for d in donors)])
    return out.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Regenerate the ID table")
    parser.add_argument("--verify-seed", action="store_true", help="Recreate the first pairing using NumPy")
    args = parser.parse_args()
    content = csv_text(assignments(verify_seed=args.verify_seed))
    if args.write:
        TABLE.write_bytes(content.encode("utf-8"))
    require(TABLE.read_text(encoding="utf-8-sig") == content, "The published table differs")
    print("OK: 50 clips, 200 optimization assignments, 0 same-clip image overlaps.")
    if args.verify_seed:
        print("Seed-0 pairing matches all 50 first portraits.")


if __name__ == "__main__":
    main()

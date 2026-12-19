"""Run MUTE's protect/protect_audio_multi.py with a seed.

The upstream script sets no seed, while the paper reports mean +/- std over three seeds.
This wrapper reseeds python/numpy/torch (CPU and CUDA) from (seed, speaker_id) just before
each speaker is processed, so the PGD init, VAE latent sample, KL target noise and timesteps
are reproducible and do not depend on which subset of speakers is run.

Run from the MUTE repo root (upstream resolves configs relative to cwd):
  cd $ROOT/MUTE && $MUTE_PY $ROOT/scripts/protect_seeded.py --seed 0 \
      --dataset_dir ... --output_dir ... [other protect_audio_multi.py args]
"""
import argparse
import hashlib
import os
import random
import sys

import numpy as np
import torch


def speaker_seed(base_seed: int, speaker_id: str) -> int:
    digest = hashlib.sha256(f"{base_seed}:{speaker_id}".encode()).digest()
    return int.from_bytes(digest[:4], "little")


def main():
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--seed", type=int, required=True)
    args, rest = pre.parse_known_args()

    sys.path.insert(0, os.path.join(os.getcwd(), "protect"))
    import protect_audio_multi as pam  # noqa: E402

    original = pam._preprocess_speaker_image

    def seeded(image_processor, source_image_path, cache_path, face_expand_ratio):
        speaker_id = os.path.basename(os.path.dirname(source_image_path))
        s = speaker_seed(args.seed, speaker_id)
        random.seed(s)
        np.random.seed(s)
        torch.manual_seed(s)  # also seeds every CUDA device
        print(f"[seed] base={args.seed} speaker={speaker_id} seed={s}", flush=True)
        return original(image_processor, source_image_path, cache_path, face_expand_ratio)

    pam._preprocess_speaker_image = seeded
    sys.argv = [sys.argv[0]] + rest
    pam.main()


if __name__ == "__main__":
    main()

# Harmonic Flow Bridge for audio-driven talking heads

This repository contains research code for a paired evaluation of audio perturbations on
[Hallo](https://github.com/fudan-generative-vision/hallo). The main experiment asks whether a
loss on lip-region features during the early denoising steps can disrupt audio–video synchrony
while preserving intelligible speech. The model weights stay frozen. The optimized input is the
16 kHz waveform.

See the [50 portrait assignments](portrait-pairs/assignments.csv) and the
[reproduction guide (English / 한국어)](portrait-pairs/README.md) to check which
images were used to optimize each waveform and which image was held out for testing.

## Experiment

The evaluation uses 50 full-length TalkingHead-1KH clips with matched portraits and seed 42.
Each optimized condition uses 50 PGD updates, a step size of 0.0002 and an L-infinity budget
of 0.004. The MUTE baseline uses the same 50-update budget as the other conditions.

| Arm | Objective | Bridge indices in denoising order |
| --- | --- | --- |
| C | Original waveform | None |
| M | [MUTE](https://github.com/jindl465/MUTE) | None |
| H | MUTE plus harmonic bridge | 8, 16, 24, 32 |
| P | Harmonic bridge alone | 1, 3, 5, 7 |
| D (additional version) | Mean harmonic bridge loss over multiple donor portraits | 1, 3, 5, 7 |

For P, each update selects one 16-frame block and one cached state from the original-audio
trajectory. The bridge compares the predicted latent with a harmonic interpolation inside
the lip mask and the clean latent. All parts of the utterance are sampled. The four
zero-based indices refer to **diffusion time**. Final rendering uses all 40 denoising steps
after separating the vocals again from the waveform saved after update 50.

The primary comparison uses SyncNet confidence with the same original audio for each video.
Positive M−P and H−P differences indicate lower confidence for P. SNR and STOI differences
use P minus the reference. All measured pairs are included. H and P differ in both the
loss and the step schedule, so this comparison cannot isolate either change.

## Multi-portrait extension

[D](mig-multi/README.md) tests whether optimizing one waveform against multiple
portraits transfers better to the matched portrait held out for that clip. D uses
the same initialization, block schedule and waveform bounds as P. Each donor
has its own clean trajectory, lip mask and harmonic target. The optimizer averages
waveform gradients over donors **before** taking their sign and updates the single
waveform once. Four donors are the default, giving four times as many gradient
evaluations per update as P. This is a new experimental condition with no reported
performance results. The existing P protocol and results stay separate.

Preview the assignments without models or run the synthetic tests with PyTorch.

```sh
python -X utf8 -I mig-multi/build.py --donors 4
python -X utf8 -I mig-multi/test_multi.py -v
```

## Source map

| Directory | Purpose |
| --- | --- |
| [mig-multi](mig-multi/) | D protocol builder, multi-portrait gradient calculation, paired P/D comparison and [Korean run guide](mig-multi/README.md) |
| [mig-pure](mig-pure/) | [Waveform optimization](mig-pure/fit_pure.py), [protocol](mig-pure/protocol.json), launch scripts, validation and collection |
| [mig-pure/runtime](mig-pure/runtime/) | Runtime adapted from P for both P and D, including the [trajectory capture and renderer](mig-pure/runtime/render_dev.py) |
| [mig-eval50](mig-eval50/) | [C/M/H protocol](mig-eval50/protocol.json), [evaluation manifest](mig-eval50/clips.csv), paired metrics and exports |
| [mig-dev](mig-dev/) | Development conditions, [combined loss](mig-dev/fit_dev.py) and attention analysis |
| [mig-probe](mig-probe/) | Initial probes, environment scripts and source bundling |
| [hallo-runtime](hallo-runtime/) | Hallo model loading, audio features and video helpers |
| [scripts](scripts/) and [followup](followup/) | Earlier baseline reproduction and pilot experiments |
| [flow-bridge-plan](flow-bridge-plan/) | Original planning manifests. Use the per-run protocols above for the executed settings. |

## Check the public snapshot

With Python 3.11 or newer, run the following command from the repository root.

```sh
python -X utf8 -I mig-pure/test_pure.py -v
```

The tests check the schedule, protocol hashes, objective and acceptance or rejection of
synthetic result records. The deployment receipt test is skipped when no local run exists.
These checks require neither CUDA nor access to the dataset.

## Reproducing a run

This is the experiment source and configuration snapshot. Full GPU execution depends on
separately provisioned inputs and the earlier experiment directories.

1. Prepare TalkingHead-1KH inputs following the [clip manifest](mig-eval50/clips.csv).
   Obtain the MUTE and Hallo sources and model assets separately. The original revision
   pins are in [00_setup_env.sh](scripts/00_setup_env.sh). The GPU jobs also require the
   Harmonic Flow Bridge package with `bridge.py` and `harmonic.py`. The expected file
   hashes are recorded in the [protocol](mig-pure/protocol.json).
2. Set `MUTE_RESULTS_ROOT` to the local directory containing `flow-bridge-v1` and
   `MUTE_REMOTE_USER` to the cluster account. The site-specific Windows transfer scripts
   use a separately installed `hangang` adapter and an existing SSH connection.
3. The [paired builder](mig-eval50/deploy.py) consumes archived development sources.
   The [P builder](mig-pure/deploy.py) consumes verified C/M/H controls, including
   `results-20261219/verified.json` and the corresponding per-clip files. On a prepared
   workspace, `python mig-pure/deploy.py build` creates a new bundle and refuses to
   overwrite a deployed run. Read [the run notes](mig-pure/RUN.md) for worker assignments.
4. The GPU environment uses four independent H100 NVL MIG allocations. Each worker handles
   complete clips. The [setup script](mig-pure/setup.sh) verifies prior inputs before
   [worker.sh](mig-pure/worker.sh) runs the pipeline. Adapt the host labels, model paths
   and storage layout to your installation.

The repository excludes private connection settings, third-party research archives,
model weights, original media, generated videos and per-run results. Use datasets and
models under their respective terms.

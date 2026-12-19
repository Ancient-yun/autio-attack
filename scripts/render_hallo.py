"""Batch Hallo renderer: hallo/scripts/inference.py with the models loaded once.

The official script reloads every model per video. For hundreds of videos that costs hours,
so this file loads them once and loops over a job list. Everything per sample is copied
from inference_process() at Hallo commit 8fd7c57, with one change: the generator seed
comes from the job ("seed") instead of the fixed torch.manual_seed(42). Seed 42
reproduces the official script.

Jobs file: JSON list of {"image": ..., "audio": ..., "output": ..., "seed": int}.
Finished outputs are skipped, so an interrupted run can simply be restarted.

Run from the hallo repo root with the hallo venv:
  cd $ROOT/hallo && $HALLO_PY $ROOT/scripts/render_hallo.py --jobs jobs.json --log render_log.jsonl
"""
import argparse
import json
import os
import sys
import time

import torch
from diffusers import AutoencoderKL, DDIMScheduler
from omegaconf import OmegaConf

sys.path.insert(0, os.path.join(os.getcwd(), "scripts"))
from inference import Net, process_audio_emb  # noqa: E402  (hallo/scripts/inference.py)

from hallo.animate.face_animate import FaceAnimatePipeline  # noqa: E402
from hallo.datasets.audio_processor import AudioProcessor  # noqa: E402
from hallo.datasets.image_processor import ImageProcessor  # noqa: E402
from hallo.models.audio_proj import AudioProjModel  # noqa: E402
from hallo.models.face_locator import FaceLocator  # noqa: E402
from hallo.models.image_proj import ImageProjModel  # noqa: E402
from hallo.models.unet_2d_condition import UNet2DConditionModel  # noqa: E402
from hallo.models.unet_3d import UNet3DConditionModel  # noqa: E402
from hallo.utils.util import tensor_to_video  # noqa: E402


def build(config, device, weight_dtype):
    """Section 4 of inference_process(): build modules and the pipeline."""
    sched_kwargs = OmegaConf.to_container(config.noise_scheduler_kwargs)
    if config.enable_zero_snr:
        sched_kwargs.update(
            rescale_betas_zero_snr=True,
            timestep_spacing="trailing",
            prediction_type="v_prediction",
        )
    val_noise_scheduler = DDIMScheduler(**sched_kwargs)
    sched_kwargs.update({"beta_schedule": "scaled_linear"})

    vae = AutoencoderKL.from_pretrained(config.vae.model_path)
    reference_unet = UNet2DConditionModel.from_pretrained(config.base_model_path, subfolder="unet")
    denoising_unet = UNet3DConditionModel.from_pretrained_2d(
        config.base_model_path,
        config.motion_module_path,
        subfolder="unet",
        unet_additional_kwargs=OmegaConf.to_container(config.unet_additional_kwargs),
        use_landmark=False,
    )
    face_locator = FaceLocator(conditioning_embedding_channels=320)
    image_proj = ImageProjModel(
        cross_attention_dim=denoising_unet.config.cross_attention_dim,
        clip_embeddings_dim=512,
        clip_extra_context_tokens=4,
    )
    audio_proj = AudioProjModel(
        seq_len=5, blocks=12, channels=768, intermediate_dim=512, output_dim=768, context_tokens=32,
    ).to(device=device, dtype=weight_dtype)

    vae.requires_grad_(False)
    image_proj.requires_grad_(False)
    reference_unet.requires_grad_(False)
    denoising_unet.requires_grad_(False)
    face_locator.requires_grad_(False)
    audio_proj.requires_grad_(False)
    reference_unet.enable_gradient_checkpointing()
    denoising_unet.enable_gradient_checkpointing()

    net = Net(reference_unet, denoising_unet, face_locator, image_proj, audio_proj)
    m, u = net.load_state_dict(
        torch.load(os.path.join(config.audio_ckpt_dir, "net.pth"), map_location="cpu"))
    assert len(m) == 0 and len(u) == 0, "Fail to load correct checkpoint."

    pipeline = FaceAnimatePipeline(
        vae=vae,
        reference_unet=net.reference_unet,
        denoising_unet=net.denoising_unet,
        face_locator=net.face_locator,
        scheduler=val_noise_scheduler,
        image_proj=net.imageproj,
    )
    pipeline.to(device=device, dtype=weight_dtype)
    return net, pipeline


def render(job, config, net, pipeline, image_processor, audio_processor, save_path):
    """Sections 3 and 5 of inference_process() for one job."""
    clip_length = config.data.n_sample_frames
    img_size = (config.data.source_image.width, config.data.source_image.height)
    motion_scale = [config.pose_weight, config.face_weight, config.lip_weight]

    (source_image_pixels, source_image_face_region, source_image_face_emb,
     source_image_full_mask, source_image_face_mask, source_image_lip_mask) = \
        image_processor.preprocess(job["image"], save_path, config.face_expand_ratio)
    audio_emb, audio_length = audio_processor.preprocess(job["audio"], clip_length)

    audio_emb = process_audio_emb(audio_emb)
    source_image_pixels = source_image_pixels.unsqueeze(0)
    source_image_face_region = source_image_face_region.unsqueeze(0)
    source_image_face_emb = torch.tensor(source_image_face_emb.reshape(1, -1))
    source_image_full_mask = [mask.repeat(clip_length, 1) for mask in source_image_full_mask]
    source_image_face_mask = [mask.repeat(clip_length, 1) for mask in source_image_face_mask]
    source_image_lip_mask = [mask.repeat(clip_length, 1) for mask in source_image_lip_mask]

    times = audio_emb.shape[0] // clip_length
    tensor_result = []
    generator = torch.manual_seed(int(job["seed"]))
    for t in range(times):
        if len(tensor_result) == 0:
            motion_zeros = source_image_pixels.repeat(config.data.n_motion_frames, 1, 1, 1)
            motion_zeros = motion_zeros.to(dtype=source_image_pixels.dtype, device=source_image_pixels.device)
            pixel_values_ref_img = torch.cat([source_image_pixels, motion_zeros], dim=0)
        else:
            motion_frames = tensor_result[-1][0]
            motion_frames = motion_frames.permute(1, 0, 2, 3)
            motion_frames = motion_frames[0 - config.data.n_motion_frames:]
            motion_frames = motion_frames * 2.0 - 1.0
            motion_frames = motion_frames.to(dtype=source_image_pixels.dtype, device=source_image_pixels.device)
            pixel_values_ref_img = torch.cat([source_image_pixels, motion_frames], dim=0)
        pixel_values_ref_img = pixel_values_ref_img.unsqueeze(0)

        audio_tensor = audio_emb[t * clip_length: min((t + 1) * clip_length, audio_emb.shape[0])]
        audio_tensor = audio_tensor.unsqueeze(0)
        audio_tensor = audio_tensor.to(device=net.audioproj.device, dtype=net.audioproj.dtype)
        audio_tensor = net.audioproj(audio_tensor)

        pipeline_output = pipeline(
            ref_image=pixel_values_ref_img,
            audio_tensor=audio_tensor,
            face_emb=source_image_face_emb,
            face_mask=source_image_face_region,
            pixel_values_full_mask=source_image_full_mask,
            pixel_values_face_mask=source_image_face_mask,
            pixel_values_lip_mask=source_image_lip_mask,
            width=img_size[0],
            height=img_size[1],
            video_length=clip_length,
            num_inference_steps=config.inference_steps,
            guidance_scale=config.cfg_scale,
            generator=generator,
            motion_scale=motion_scale,
        )
        tensor_result.append(pipeline_output.videos)

    tensor_result = torch.cat(tensor_result, dim=2).squeeze(0)[:, :audio_length]
    out = job["output"]
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    tmp = out[:-4] + ".partial.mp4"
    tensor_to_video(tensor_result, tmp, job["audio"])
    os.replace(tmp, out)
    return times


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--log", required=True, help="JSONL file; one line per rendered video")
    ap.add_argument("--config", default="configs/inference/default.yaml")
    ap.add_argument("--save_path", default=".cache/batch", help="scratch dir for masks / vocals")
    args = ap.parse_args()

    jobs = json.load(open(args.jobs))
    todo = [j for j in jobs if not os.path.exists(j["output"])]
    print(f"jobs: {len(jobs)} total, {len(todo)} to render", flush=True)
    if not todo:
        return

    config = OmegaConf.load(args.config)
    device = torch.device("cuda")
    weight_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(config.weight_dtype, torch.float32)
    os.makedirs(args.save_path, exist_ok=True)

    t0 = time.time()
    net, pipeline = build(config, device, weight_dtype)
    image_processor = ImageProcessor(
        (config.data.source_image.width, config.data.source_image.height), config.face_analysis.model_path)
    sep = config.audio_separator.model_path
    audio_processor = AudioProcessor(
        config.data.driving_audio.sample_rate, config.data.export_video.fps, config.wav2vec.model_path,
        config.wav2vec.features == "last", os.path.dirname(sep), os.path.basename(sep),
        os.path.join(args.save_path, "audio_preprocess"))
    print(f"models loaded in {time.time() - t0:.1f}s", flush=True)

    try:
        for i, job in enumerate(todo, 1):
            t = time.time()
            clips = render(job, config, net, pipeline, image_processor, audio_processor, args.save_path)
            dt = time.time() - t
            rec = {"output": job["output"], "seed": job["seed"], "clips": clips, "sec": round(dt, 1),
                   "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}
            with open(args.log, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"[{i}/{len(todo)}] {job['output']} {dt:.1f}s ({clips} clips)", flush=True)
    finally:
        image_processor.close()
        audio_processor.close()


if __name__ == "__main__":
    main()

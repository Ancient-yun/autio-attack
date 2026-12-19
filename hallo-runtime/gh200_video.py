"""One full-length /a/ Hallo validation on an idle GH200, from precomputed face and vocal inputs."""
import os,sys,time,json,hashlib,gc,subprocess,math,platform
from pathlib import Path
start = time.perf_counter()
import torch
import numpy as np
import soundfile as sf
from safetensors.torch import load_file
from transformers import Wav2Vec2FeatureExtractor
from diffusers import AutoencoderKL, DDIMScheduler
from hallo.models.wav2vec import Wav2VecModel
from hallo.models.audio_proj import AudioProjModel
from hallo.models.face_locator import FaceLocator
from hallo.models.image_proj import ImageProjModel
from hallo.models.unet_2d_condition import UNet2DConditionModel
from hallo.models.unet_3d import UNet3DConditionModel
from hallo.animate.face_animate import FaceAnimatePipeline

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def timing():
    torch.cuda.synchronize()
    return time.perf_counter()

def report(stage, **values):
    print(json.dumps(dict(stage=stage,wall_s=round(time.perf_counter()-start,3),**values)),flush=True)

def get_net(weights, config):
    # The complete trained state is strict-loaded over all base and motion weights in Hallo.
    # Instantiate from the original configurations without transferring the superseded tensors.
    unet = json.loads((weights/'unet.json').read_text())
    net = torch.nn.Module()
    net.reference_unet = UNet2DConditionModel.from_config(dict(unet))
    unet.update(_class_name='UNet3DConditionModel',
        down_block_types=['CrossAttnDownBlock3D']*3+['DownBlock3D'],
        up_block_types=['UpBlock3D']+['CrossAttnUpBlock3D']*3,
        mid_block_type='UNetMidBlock3DCrossAttn')
    net.denoising_unet = UNet3DConditionModel.from_config(unet,**config['unet_additional_kwargs'])
    net.face_locator=FaceLocator(conditioning_embedding_channels=320)
    net.imageproj=ImageProjModel(cross_attention_dim=net.denoising_unet.config.cross_attention_dim,
                                clip_embeddings_dim=512,clip_extra_context_tokens=4)
    net.audioproj=AudioProjModel(seq_len=5,blocks=12,channels=768,intermediate_dim=512,
                                output_dim=768,context_tokens=32)
    state=torch.load(weights/'net.pth',map_location='cpu',mmap=True,weights_only=True)
    net.load_state_dict(state,strict=True,assign=True)
    n=len(state)
    del state
    report('strict_load',tensors=n)
    net.eval().requires_grad_(False).to(device='cuda',dtype=torch.float16)
    vae=AutoencoderKL.from_pretrained(str(weights/'vae'),local_files_only=True)
    vae.eval().requires_grad_(False).to(device='cuda',dtype=torch.float16)
    kwargs=config['noise_scheduler_kwargs'].copy()
    if config['enable_zero_snr']:
        kwargs.update(rescale_betas_zero_snr=True,timestep_spacing='trailing',prediction_type='v_prediction')
    pipe=FaceAnimatePipeline(vae=vae,reference_unet=net.reference_unet,denoising_unet=net.denoising_unet,
                             face_locator=net.face_locator,scheduler=DDIMScheduler(**kwargs),image_proj=net.imageproj)
    pipe.set_progress_bar_config(disable=True)
    return net,pipe,n

def load_vocals(wav2vec_dir, voice, block):
    # Match AudioProcessor.preprocess after the 16 kHz extraction and separation.
    speech, sr=sf.read(voice,dtype='float32',always_2d=True)
    speech=speech.mean(axis=1)
    assert sr==16000 and np.isfinite(speech).all()
    norm=Wav2Vec2FeatureExtractor.from_pretrained(str(wav2vec_dir),local_files_only=True)
    encoder=Wav2VecModel.from_pretrained(str(wav2vec_dir),local_files_only=True).eval().requires_grad_(False).cuda()
    values=np.squeeze(norm(speech,sampling_rate=sr).input_values)
    length=math.ceil(len(values)/sr*25)
    pad=(-length)%block
    x=torch.from_numpy(values).float().cuda()
    if pad:x=torch.nn.functional.pad(x,(0,pad*640))
    y=encoder(x.unsqueeze(0),seq_len=length+pad,output_hidden_states=True)
    audio=torch.stack(y.hidden_states[1:],dim=1).squeeze(0).permute(1,0,2).cpu()
    assert audio.shape==(length+pad,12,768) and torch.isfinite(audio).all()
    inds=(torch.arange(len(audio))[:,None]+torch.arange(-2,3)[None,:]).clamp(0,len(audio)-1)
    return audio[inds],length

def mux(frames, source, target, ffmpeg):
    # Keep the complete sound track. Last video frame spans the partial final 40 ms interval.
    tmp=target.with_suffix('.partial.mp4')
    cmd=[str(ffmpeg),'-nostdin','-hide_banner','-loglevel','error','-y','-f','rawvideo',
         '-pixel_format','rgb24','-video_size','512x512','-framerate','25','-i','pipe:0','-i',str(source),
         '-map','0:v:0','-map','1:a:0','-c:v','libx264','-crf','18','-threads','2','-preset','fast',
         '-pix_fmt','yuv420p','-c:a','aac','-ar','44100','-b:a','128k','-movflags','+faststart',str(tmp)]
    subprocess.run(cmd,input=frames.tobytes(),check=True)
    subprocess.run([str(ffmpeg),'-v','error','-xerror','-i',str(tmp),'-map','0:v:0','-map','0:a:0','-f','null','-'],check=True)
    assert tmp.stat().st_size>10000
    tmp.replace(target)

@torch.no_grad()
def main():
    prep,weights,wav2vec,source,ffmpeg,out=map(Path,sys.argv[1:7])
    torch.set_num_threads(2)
    assert torch.cuda.device_count()==1 and 'GH200' in torch.cuda.get_device_name()
    cfg=json.loads((prep/'config.json').read_text())
    meta=json.loads((prep/'input.json').read_text())
    assert meta['condition']=='art_a' and meta['id']=='0048' and meta['seed']==42
    assert source.name=='0048_art_a.wav' and digest(source)==meta['sha256']
    assert digest(prep/'vocals.wav')==meta['vocal_sha'] and digest(prep/'face.safetensors')==meta['face_sha']
    target=out/source.with_suffix('.mp4').name
    assert not target.exists(), 'An output already exists'
    block=cfg['data']['n_sample_frames']
    n_motion=cfg['data']['n_motion_frames']
    assert (cfg['inference_steps'],block,n_motion,cfg['cfg_scale'],cfg['weight_dtype'])==(40,16,2,3.5,'fp16')
    t0=timing()
    report('device',gpu=torch.cuda.get_device_name(),hostname=platform.node(),torch=torch.__version__)
    net,pipe,state_count=get_net(weights,cfg)
    t1=timing()
    report('model_ready',sec=round(t1-t0,3))
    f=load_file(str(prep/'face.safetensors'))
    pixels=f['pixels'].unsqueeze(0)
    region=f['region'].unsqueeze(0)
    masks=[[f[f'mask_{i}_{j}'].repeat(block,1) for j in range(4)] for i in range(3)]
    emb,length=load_vocals(wav2vec,prep/'vocals.wav',block)
    assert length==meta['frames']
    gen=torch.manual_seed(meta['seed'])
    results=[]
    times=[]
    blocks=len(emb)//block
    assert blocks==5
    t2=timing()
    report('features_ready',sec=round(t2-t1,3),frames=length,blocks=blocks)
    for i in range(blocks):
        b=timing()
        if i==0:
            motion=pixels.repeat(n_motion,1,1,1)
        else:
            motion=(results[-1][0].permute(1,0,2,3)[-n_motion:]*2-1).to(pixels)
        ref=torch.cat([pixels,motion],dim=0).unsqueeze(0)
        values=emb[i*block:(i+1)*block].unsqueeze(0).to(device='cuda',dtype=torch.float16)
        projected=net.audioproj(values)
        frames=pipe(ref_image=ref,audio_tensor=projected,face_emb=f['face'],face_mask=region,
                    pixel_values_full_mask=masks[0],pixel_values_face_mask=masks[1],pixel_values_lip_mask=masks[2],
                    width=512,height=512,video_length=block,num_inference_steps=cfg['inference_steps'],
                    guidance_scale=cfg['cfg_scale'],generator=gen,
                    motion_scale=[cfg['pose_weight'],cfg['face_weight'],cfg['lip_weight']]).videos
        assert frames.shape==(1,3,block,512,512) and torch.isfinite(frames).all()
        results.append(frames.cpu())
        times.append(timing()-b)
        report('block',index=i+1,sec=round(times[-1],3))
    t3=timing()
    rgb=torch.cat(results,dim=2)[0,:,:length].permute(1,2,3,0)
    arr=np.clip(rgb.cpu().numpy()*255,0,255).astype('uint8')
    assert len(arr)==length and arr.std()>2
    mux(arr,source,target,ffmpeg)
    t4=timing()
    data=dict(meta,steps=cfg['inference_steps'],cfg=cfg['cfg_scale'],fps=25,size=[512,512],device=torch.cuda.get_device_name(),
              cuda_id=os.getenv('CUDA_VISIBLE_DEVICES'),host=platform.node(),weight_tensors=state_count,torch=torch.__version__,
              imports_and_init_sec=t0-start,model_sec=t1-t0,features_sec=t2-t1,render_sec=t3-t2,block_seconds=times,
              encoding_verify_sec=t4-t3,total_python_sec=t4-start,peak_allocated_gb=torch.cuda.max_memory_allocated()/1e9,
              video_bytes=target.stat().st_size,video_sha256=digest(target))
    path=out/'timing.json'
    path.write_text(json.dumps(data,indent=2,allow_nan=False))
    report('completed',path=str(target),render_sec=round(t3-t2,3),total_sec=round(t4-start,3))

if __name__=='__main__':
    main()

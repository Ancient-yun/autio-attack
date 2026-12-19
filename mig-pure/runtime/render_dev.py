"""Hallo EVAL50. Save donor trajectory without feeding a generated condition to another arm."""
import time,sys,os,math,subprocess
from pathlib import Path
import torch,soundfile as sf,numpy as np
from safetensors.torch import load_file
from devlib import *
from gh200_video import get_net,load_vocals,mux
import imageio_ffmpeg

INDICES=(1,3,5,7)
def validate_gpu():
    assert torch.cuda.device_count()==1
    prop=torch.cuda.get_device_properties(0)
    assert 'MIG' in subprocess.check_output(['nvidia-smi','-L'],text=True)
    free,total=torch.cuda.mem_get_info()
    log('device',pod=where(),gpu=prop.name,gib=total/2**30,free_gib=free/2**30)
    assert 19<total/2**30<26 and free>14*2**30
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
def face(k):
    f=ROOT/'prep'/k
    r=read(f/'face.json')
    assert r['portrait']==rows[k]['eval_png_sha256'] and sha(f/'face.safetensors')==r['sha']
    return load_file(str(f/'face.safetensors'))
def waveform(k,a):
    d=ROOT/'out'/k/a if a!='C' else ROOT/'prep'/k
    p=d/'050.wav' if a!='C' else clean(k)
    rec=read(d/'separation.json')
    assert sha(p)==rec['input'] and sha(d/'vocals.wav')==rec['voice']
    assert sf.info(p).frames==int(rows[k]['samples'])==sf.info(d/'vocals.wav').frames
    return p,d/'vocals.wav'
def run_arm(k,a,net,pipe,donor=None):
    is_cache=a=='donor'
    row=rows[k]
    subject=(donor or row['donor']) if is_cache else k
    folder=Path('out')/k
    if donor is not None:
        assert is_cache and donor != k and donor in SPEC['donors'][k]
        folder=folder/'cache'/donor
    folder.mkdir(exist_ok=True,parents=True)
    cache=folder if donor is not None else folder/'cache'
    cache.mkdir(exist_ok=True)
    target=folder/(a+'.mp4')
    record=folder/(a+'-render.json')
    src,voc=waveform(k,'C' if is_cache else a)
    total=int(row['blocks16'])
    if record.exists():
        saved=read(record)
        assert saved['subject']==subject and saved['clip']==k and saved['arm']==a
        assert sha(src)==saved['audio'] and sha(target)==saved['video'] and sha(voc)==saved['voice']
        if is_cache:assert all((cache/f"{j:02d}.pt").exists() for j in range(total))
        log("already_rendered",clip=k,arm=a)
        return
    f=face(subject)
    cfg=read('config.json')
    assert cfg["inference_steps"]==40 and cfg["cfg_scale"]==3.5 and cfg['data']['n_motion_frames']==2
    start=time.monotonic()
    audio,length=load_vocals(BASE,voc,16)
    assert length==int(row["frames"]) and len(audio)==total*16
    pixels=f['pixels'][None]
    masks=[[f[f'mask_{i}_{j}'].repeat(16,1) for j in range(4)] for i in range(3)]
    gen=torch.manual_seed(42)
    rendered=[]
    times=[]
    for b in range(total):
        path=cache/f"{b:02d}.pt"
        intermediate=cache/f'start-{a}-{b:02d}.pt'
        if intermediate.exists() and (not is_cache or path.is_file()):
            prev=torch.load(intermediate,weights_only=True,map_location='cpu')
            assert prev['source']==sha(src) and prev['arm']==a and prev['clip']==k
            rendered.append(prev['frames'])
            gen.set_state(prev['rng'])
            times.append(prev['seconds'])
            continue
        tic=time.monotonic()
        motion=pixels.repeat(2,1,1,1) if b==0 else (rendered[-1][0].permute(1,0,2,3)[-2:]*2-1).to(pixels)
        ref=torch.cat([pixels,motion],dim=0)[None]
        projection=net.audioproj(audio[16*b:16*b+16][None].to(device='cuda',dtype=torch.float16))
        count=[]
        states={}
        d=dict(clip=k,subject=subject,index=b,valid=min(16,length-16*b),src=sha(src),seed=42)
        def pre(mod,args,kw):
            i=len(count)
            count.append(int(args[1]))
            if is_cache and i in INDICES:
                states[i]=(args[0].detach().clone(),args[1].detach().clone())
                if i==INDICES[0]:
                    d['kw']={key:value for key,value in kw.items() if key!='audio_embedding'}
                    d['banks']=[list(m.bank) for m in mod.modules() if hasattr(m,'bank')]
                    assert any(d['banks'])
        def done(i,t,z):
            if is_cache and i==39:d['clean']=z.detach().clone().float()
        hook=net.denoising_unet.register_forward_pre_hook(pre,with_kwargs=True)
        try:
            frames=pipe(ref_image=ref,audio_tensor=projection,face_emb=f['face'],face_mask=f['region'][None],
                pixel_values_full_mask=masks[0],pixel_values_face_mask=masks[1],pixel_values_lip_mask=masks[2],
                width=512,height=512,video_length=16,num_inference_steps=40,guidance_scale=3.5,generator=gen,
                callback=done,motion_scale=[cfg[k2+'_weight'] for k2 in ('pose','face','lip')]).videos
        finally:hook.remove()
        assert len(count)==40 and frames.shape==(1,3,16,512,512) and torch.isfinite(frames).all()
        if is_cache:
            assert set(states)==set(INDICES) and 'clean' in d
            assert [count[i] for i in INDICES]==[974,924,874,824], count
            d['states']=states
            torch.save(d,path.with_suffix('.part'))
            path.with_suffix('.part').replace(path)
        rendered.append(frames.cpu())
        times.append(time.monotonic()-tic)
        torch.save(dict(frames=rendered[-1],rng=gen.get_state(),arm=a,source=sha(src),clip=k,seconds=times[-1]),intermediate.with_suffix('.part'))
        intermediate.with_suffix('.part').replace(intermediate)
        log('block',clip=k,arm=a,block=b+1,total=total,valid=d['valid'],seconds=times[-1],peak_gib=torch.cuda.max_memory_allocated()/2**30)
        del d,states,frames
    x=torch.cat(rendered,dim=2)[0,:,:length].permute(1,2,3,0)
    arr=np.clip(x.numpy()*255,0,255).astype('uint8')
    assert len(arr)==length and arr.std()>2
    mux(arr,src,target,Path(imageio_ffmpeg.get_ffmpeg_exe()))
    save(record,dict(clip=k,arm=a,seed=42,steps=40,frames=length,subject=subject,times=times,
         audio=sha(src),video=sha(target),voice=sha(voc),seconds=time.monotonic()-start))
    log('rendered',clip=k,arm=a,frames=length,seconds=time.monotonic()-start)
@torch.no_grad()
def main():
    k=sys.argv[1]
    assert k in slots[where()]
    validate_gpu()
    net,pipe,_=get_net(BASE/'hallo',read('config.json'))
    for a in sys.argv[2:]:
        assert a=='donor' or a in SPEC['arms']
        if a=='donor' and 'donors' in SPEC:
            for subject in SPEC['donors'][k]:
                run_arm(k,a,net,pipe,donor=subject)
        else:
            run_arm(k,a,net,pipe)
if __name__=='__main__':main()

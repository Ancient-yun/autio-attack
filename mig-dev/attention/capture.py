"""Read-only Hallo inference probe. Reconstruct conditional lip cross-attention without changing attention processors."""
from pathlib import Path
import time, hashlib, json, math, platform
import torch
import torch.nn.functional as F
import numpy as np
from safetensors.torch import load_file
from gh200_video import get_net, load_vocals

RUN=Path('../fb-dev8-20261218-0005').resolve()
WEIGHTS=RUN.parents[1]/'data'/'a86-full-20261214-1117'
SAMPLES=(8,16,24,32)
ARMS='CMH'
B=1
def read(p): return json.loads(p.read_text())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x): Path(p).write_text(json.dumps(x,indent=2,allow_nan=False))
def up(x):
    side=math.isqrt(x.shape[-1])
    return F.interpolate(x.flatten(1).view(16,1,side,side),size=(64,64),mode='bilinear',align_corners=False)[:,0]
def heads(x,h):
    assert x.shape[0]==32
    return x[16:].reshape(16,x.size(1),h,-1).transpose(1,2).float()
def js(p,q):
    mid=((p+q)*.5).clamp_min(1e-30)
    return ((torch.xlogy(p,p/mid)+torch.xlogy(q,q/mid))*(.5/math.log(2))).sum(-1).mean(1).clamp_min(0)
class Recorder:
    def __init__(self,unet):
        self.modules={name:module for name,module in unet.named_modules()
                      if getattr(module,'attn2_2',None) is not None and hasattr(module,'zero_conv_lip')}
        assert self.modules
        self.handlers=[unet.register_forward_pre_hook(self.step)]
        self.proj={}
        for name,mod in self.modules.items():
            attn=mod.attn2_2
            assert getattr(attn,'norm_q',None) is None and getattr(attn,'norm_k',None) is None
            for field in ('to_q','to_k','to_v'):
                self.handlers.append(getattr(attn,field).register_forward_hook(self.record(field)))
            self.handlers.append(attn.to_out[0].register_forward_pre_hook(self.measure(name,attn)))
            self.handlers.append(mod.zero_conv_lip.register_forward_hook(self.branch(name)))
        print('layers',len(self.modules),'processor',type(attn.processor).__name__,'heads',attn.heads,flush=True)
    def reset(self,mask):
        self.refs={}
        self.data={}
        self.layer={}
        self.mask=mask.bool().to('cuda')
        self.validation=[]
        self.dim={}
        self.comparisons={}
    def arm(self,a):
        self.a=a
        self.i=-1
        self.ts=[]
    def step(self,_mod,args):
        self.i+=1
        self.ts.append(int(args[1]))
    def record(self,field):
        def hook(mod,args,y):
            if self.i in SAMPLES:self.proj[field]=y
        return hook
    def accumulate(self,k,name,tensor):
        z=up(tensor)
        if k not in self.data:
            self.data[k]=torch.zeros((len(SAMPLES),16,64,64),device='cuda')
        self.data[k][SAMPLES.index(self.i)]+=z/len(self.modules)
        self.layer.setdefault(k,{})[(self.i,name)]=torch.stack((z[:,self.mask].mean(-1),z[:,~self.mask].mean(-1)),1)
    def measure(self,name,attn):
        def hook(mod,args):
            if self.i not in SAMPLES:return
            assert len(self.proj)==3
            q,k,v=[heads(self.proj[key],attn.heads) for key in ('to_q','to_k','to_v')]
            self.proj.clear()
            assert k.shape[2]==v.shape[2]==32
            p=((q@k.transpose(-1,-2))*attn.scale).softmax(-1)
            actual=heads(args[0],attn.heads)
            err=torch.linalg.vector_norm(p@v-actual)/torch.linalg.vector_norm(actual).clamp_min(1e-12)
            self.validation.append(torch.stack((err,(p.sum(-1)-1).abs().max())))
            self.dim[name]=[math.isqrt(q.size(2)),attn.heads,k.size(2)]
            self.accumulate(self.a+'_peak',name,p.amax(-1).mean(1))
            self.accumulate(self.a+'_entropy',name,(-torch.xlogy(p,p).sum(-1)/math.log(32)).mean(1))
            pair=(self.i,name)
            for r in ARMS[:ARMS.index(self.a)]:
                ref=self.refs[r,pair]
                self.accumulate(r+self.a+'_js',name,js(ref,p))
                if self.a=='H':del self.refs[r,pair]
            if self.a!='H':self.refs[self.a,pair]=p
        return hook
    def branch(self,name):
        def hook(mod,args,y):
            if self.i not in SAMPLES:return
            # Learned 1x1 convolution output after the lip mask, before residual addition.
            rms=y[16:].float().square().mean(1).sqrt()
            self.accumulate(self.a+'_branch',name,rms.flatten(1))
        return hook
    def finish(self,k,meta):
        assert not self.refs and not self.proj and len(self.validation)==len(SAMPLES)*3*len(self.modules)
        errors=torch.stack(self.validation).amax(0).tolist()
        assert errors[0]<.015 and errors[1]<1e-5,errors
        arrays={key:x.cpu().numpy() for key,x in self.data.items()}
        for key,rows in self.layer.items():
            arrays[key+'_regions']=torch.stack([torch.stack([rows[i,n] for n in self.modules]) for i in SAMPLES]).cpu().numpy()
        arrays['mask']=self.mask.cpu().numpy()
        assert all(np.isfinite(x).all() for x in arrays.values())
        np.savez_compressed(k+'.npz',**arrays)
        meta.update(layers=list(self.modules),dimensions=self.dim,checks=len(self.validation),
            relative_l2_max=errors[0],sum_error_max=errors[1],npz_sha=sha(Path(k+'.npz')),
            peak_gib=torch.cuda.max_memory_allocated()/2**30)
        save(k+'.json',meta)
        print('verified',k,errors,meta['peak_gib'],flush=True)
    def close(self):
        for h in self.handlers:h.remove()

@torch.no_grad()
def main():
    start=time.perf_counter()
    assert torch.cuda.device_count()==1 and 'GH200' in torch.cuda.get_device_name()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    cfg=read(RUN/'config.json')
    assert cfg['inference_steps']==40 and cfg['cfg_scale']==3.5
    print('Loading',torch.__version__,torch.cuda.get_device_name(),flush=True)
    net,pipe,_=get_net(WEIGHTS/'hallo',cfg)
    rec=Recorder(net.denoising_unet)
    for k in ('0036','0077'):
        prep=RUN/'prep'/k
        folder=RUN/'out'/k
        face=read(prep/'face.json')
        fit=read(folder/'fit-config.json')
        assert fit['fixed_frame']==16 and fit['seed']==42 and fit['version']['config.json']==sha(RUN/'config.json')
        assert sha(prep/'face.safetensors')==face['sha']
        f=load_file(str(prep/'face.safetensors'))
        mask=f['mask_2_0'].reshape(64,64)>=.5
        assert mask.sum().item()==face['lip_count']
        rec.reset(mask)
        masks=[[f[f'mask_{i}_{j}'].repeat(16,1) for j in range(4)] for i in range(3)]
        meta=dict(run=RUN.name,clip=k,seed=42,block=B,selected=list(SAMPLES),face=face,arms={},
                  torch=torch.__version__,host=platform.node(),gpu=torch.cuda.get_device_name())
        for arm in ARMS:
            tick=time.perf_counter()
            src=prep if arm=='C' else folder/arm
            vocal=src/'vocals.wav'
            record=read(folder/(arm+'-render.json'))
            assert record['voice']==sha(vocal) and record['subject']==k and record['seed']==42 and record['steps']==40
            assert record['audio']==(fit['version']['clean'] if arm=='C' else sha(src/'050.wav'))
            assert read(src/'separation.json')['input']==record['audio']
            def cache(b):
                obj=torch.load(folder/'cache'/f'start-{arm}-{b:02d}.pt',map_location='cpu',weights_only=True)
                assert (obj['source'],obj['clip'],obj['arm'])==(record['audio'],k,arm)
                return obj
            prev=cache(B-1)
            motion=(prev['frames'][0].permute(1,0,2,3)[-2:]*2-1).to(f['pixels'])
            ref=torch.cat([f['pixels'][None],motion],0)[None]
            audio,length=load_vocals(WEIGHTS,vocal,16)
            assert length==fit['frames'] and length>=(B+1)*16
            gen=torch.manual_seed(42)
            gen.set_state(prev['rng'])
            if arm=='C':rng=prev['rng']
            assert torch.equal(rng,prev['rng'])
            projection=net.audioproj(audio[16*B:16*(B+1)][None].to(device='cuda',dtype=torch.float16))
            rec.arm(arm)
            frames=pipe(ref_image=ref,audio_tensor=projection,face_emb=f['face'],face_mask=f['region'][None],
                pixel_values_full_mask=masks[0],pixel_values_face_mask=masks[1],pixel_values_lip_mask=masks[2],
                width=512,height=512,video_length=16,num_inference_steps=40,guidance_scale=3.5,generator=gen,
                motion_scale=[cfg[n+'_weight'] for n in ('pose','face','lip')]).videos.cpu()
            assert rec.i==39 and torch.isfinite(frames).all()
            if arm=='C':meta['schedule']=rec.ts
            assert rec.ts==meta['schedule']
            original=cache(B)
            e=(frames.float()-original['frames'].float()).abs()
            info=dict(audio=record['audio'],voice=record['voice'],frames=length,video=record['video'],
                      mae=float(e.mean()),rmse=float(e.square().mean().sqrt()),seconds=time.perf_counter()-tick)
            print('completed',k,arm,info['mae'],info['rmse'],info['seconds'],flush=True)
            meta['arms'][arm]=info
        rec.finish(k,meta)
    rec.close()
    save('done.json',dict(seconds=time.perf_counter()-start,capture_sha=sha(Path(__file__)),
        results={k:sha(Path(k+'.json')) for k in ('0036','0077')}))
if __name__=='__main__':main()

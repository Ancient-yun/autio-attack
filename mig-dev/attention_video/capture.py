"""Full unmasked spatial attention and all three audio cross-attention paths. Two DEV8 clips only."""
from pathlib import Path
import time, hashlib, json, math, platform
import torch
import torch.nn.functional as F
import numpy as np
from safetensors.torch import load_file
from gh200_video import get_net,load_vocals

RUN=Path('../fb-dev8-20261218-0005').resolve()
WEIGHTS=RUN.parents[1]/'data'/'a86-full-20261214-1117'
SAMPLES=(8,16,24,32)
ARMS='CMH'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False))
def heads(x,h):
    assert x.shape[0]==32
    return x[16:].reshape(16,x.size(1),h,-1).transpose(1,2).contiguous()
def up(x):
    side=math.isqrt(x.shape[-1])
    return F.interpolate(x.reshape(16,1,side,side),size=(64,64),mode='bilinear',align_corners=False)[:,0]
def js(p,q):
    a=((p+q)*.5).clamp_min(1e-30)
    return ((torch.xlogy(p,p/a)+torch.xlogy(q,q/a))*(.5/math.log(2))).sum(-1).mean(1).clamp_min(0)
class Probe:
    def __init__(self,unet):
        self.modules={n:m for n,m in unet.named_modules() if getattr(m,'attn2_2',None) is not None and hasattr(m,'zero_conv_lip')}
        assert len(self.modules)==16
        self.handlers=[unet.register_forward_pre_hook(self.step)]
        self.proj={}
        for name,m in self.modules.items():
            for key,s in zip(['visual','full','face','lip'],['attn1','attn2_0','attn2_1','attn2_2']):
                a=getattr(m,s)
                assert a.heads==8 and getattr(a,'norm_q',None) is None and getattr(a,'norm_k',None) is None
                for field in ('to_q','to_k','to_v'):
                    self.handlers.append(getattr(a,field).register_forward_hook(self.record(field)))
                self.handlers.append(a.to_out[0].register_forward_pre_hook(self.measure(name,a,key)))
        print('active hooks',len(self.modules)*4,type(a.processor).__name__,flush=True)
    def begin(self):
        self.data={};self.refs={};self.validation=[];self.counts={}
    def arm(self,a):
        self.a=a;self.i=-1;self.ts=[]
    def step(self,m,args):
        self.i+=1
        self.ts.append(int(args[1]))
    def record(self,field):
        def hook(m,args,y):
            if self.i in SAMPLES:self.proj[field]=y
        return hook
    def add(self,key,x):
        z=up(x)
        if key not in self.data:self.data[key]=torch.zeros_like(z)
        self.data[key].add_(z,alpha=1/(len(SAMPLES)*len(self.modules)))
        self.counts[key]=self.counts.get(key,0)+1
    def measure(self,name,a,kind):
        def hook(mod,args):
            if self.i not in SAMPLES:return
            assert len(self.proj)==3
            q,k,v=[heads(self.proj[t],a.heads) for t in ('to_q','to_k','to_v')]
            self.proj.clear()
            actual=heads(args[0],a.heads)
            if kind=='visual':
                assert q.shape==k.shape==v.shape
                # Sum incoming probabilities over ALL spatial queries. A uniform key has value 1.
                incoming=torch.zeros(k.shape[:-1],device='cuda',dtype=torch.float32)
                n=q.size(2)
                errors=[]
                for j in range(0,n,512):
                    sample=q[:,:,j:j+512]
                    w=torch.softmax((sample@k.transpose(-1,-2))*a.scale,dim=-1,dtype=torch.float32)
                    incoming.add_(w.sum(-2))
                    # Compare all rows of the SDPA result to a manual weighted sum.
                    output=w.half()@v
                    errors.append((output.float()-actual[:,:,j:j+512].float()).square().sum())
                    del w,output
                rel=(torch.stack(errors).sum()/actual.float().square().sum().clamp_min(1e-12)).sqrt()
                self.validation.append(torch.stack((rel,(incoming.mean(-1)-1).abs().max())))
                self.add(self.a+'_visual',incoming.mean(1))
            else:
                assert k.size(2)==32
                p=((q.float()@k.float().transpose(-1,-2))*a.scale).softmax(-1)
                rel=torch.linalg.vector_norm(p@v.float()-actual.float())/torch.linalg.vector_norm(actual.float()).clamp_min(1e-12)
                self.validation.append(torch.stack((rel,(p.sum(-1)-1).abs().max())))
                self.add(self.a+'_'+kind,p.amax(-1).mean(1))
                loc=(kind,self.i,name)
                for prev in ARMS[:ARMS.index(self.a)]:
                    self.add(prev+self.a+'_'+kind,js(self.refs[prev,loc],p))
                    if self.a=='H':del self.refs[prev,loc]
                if self.a!='H':self.refs[self.a,loc]=p
        return hook
    def finish(self,valid):
        assert not self.refs and not self.proj
        assert len(self.validation)==len(SAMPLES)*3*16*4
        assert len(self.data)==21 and set(self.counts.values())=={64}
        err=torch.stack(self.validation).amax(0).tolist()
        assert err[0]<.015 and err[1]<1e-5,err
        maps={k:v[:valid].cpu().numpy() for k,v in self.data.items()}
        assert all(np.isfinite(x).all() and x.min()>=0 for x in maps.values())
        return maps,err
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
    probe=Probe(net.denoising_unet)
    for k in ('0036','0077'):
        prep=RUN/'prep'/k
        folder=RUN/'out'/k
        face=read(prep/'face.json')
        fit=read(folder/'fit-config.json')
        assert fit['seed']==42 and fit['version']['config.json']==sha(RUN/'config.json')
        assert sha(prep/'face.safetensors')==face['sha']
        f=load_file(str(prep/'face.safetensors'))
        masks=[[f[f'mask_{i}_{j}'].repeat(16,1) for j in range(4)] for i in range(3)]
        meta=dict(run=RUN.name,clip=k,seed=42,selected=list(SAMPLES),face=face,arms={},blocks=[],
                  torch=torch.__version__,host=platform.node(),gpu=torch.cuda.get_device_name(),layers=list(probe.modules))
        embedded={}
        for arm in ARMS:
            src=prep if arm=='C' else folder/arm
            vocal=src/'vocals.wav'
            r=read(folder/(arm+'-render.json'))
            assert r['voice']==sha(vocal) and r['subject']==k and r['seed']==42 and r['steps']==40
            assert r['audio']==(fit['version']['clean'] if arm=='C' else sha(src/'050.wav'))
            assert read(src/'separation.json')['input']==r['audio']
            torch.manual_seed(42)
            embedded[arm],length=load_vocals(WEIGHTS,vocal,16)
            assert length==fit['frames']==r['frames'] and len(embedded[arm])==16*fit['blocks']
            meta['arms'][arm]={n:r[n] for n in ['video','audio','voice','frames']}
        results=[]
        for b in range(fit['blocks']):
            tic=time.perf_counter()
            valid=min(16,length-16*b)
            prefix=f'{k}-b{b}'
            path=Path(prefix+'.npz')
            info=Path(prefix+'.json')
            if info.exists():
                block=read(info)
                assert sha(path)==block['sha'] and block['code']==sha(Path(__file__))
                if b==0:meta['schedule']=block['schedule']
            else:
                block=dict(start=b*16,valid=valid,code=sha(Path(__file__)),errors={})
                probe.begin()
                for arm in ARMS:
                    def cache(num):
                        x=torch.load(folder/'cache'/f'start-{arm}-{num:02d}.pt',map_location='cpu',weights_only=True)
                        assert (x['source'],x['clip'],x['arm'])==(meta['arms'][arm]['audio'],k,arm)
                        return x
                    gen=torch.manual_seed(42)
                    pixels=f['pixels'][None]
                    if b:
                        prev=cache(b-1)
                        gen.set_state(prev['rng'])
                        motion=(prev['frames'][0].permute(1,0,2,3)[-2:]*2-1).to(pixels)
                    else:motion=pixels.repeat(2,1,1,1)
                    if arm=='C':rng=gen.get_state()
                    assert torch.equal(gen.get_state(),rng)
                    ref=torch.cat([pixels,motion],0)[None]
                    projection=net.audioproj(embedded[arm][16*b:16*(b+1)][None].to(device='cuda',dtype=torch.float16))
                    probe.arm(arm)
                    frames=pipe(ref_image=ref,audio_tensor=projection,face_emb=f['face'],face_mask=f['region'][None],
                        pixel_values_full_mask=masks[0],pixel_values_face_mask=masks[1],pixel_values_lip_mask=masks[2],
                        width=512,height=512,video_length=16,num_inference_steps=40,guidance_scale=3.5,generator=gen,
                        motion_scale=[cfg[n+'_weight'] for n in ('pose','face','lip')]).videos.cpu()
                    assert probe.i==39 and torch.isfinite(frames).all()
                    if b==0 and arm=='C':meta['schedule']=probe.ts
                    assert probe.ts==meta['schedule']
                    original=cache(b)
                    e=(frames.float()-original['frames'].float()).abs()[:,:,:valid]
                    block['errors'][arm]=dict(mae=float(e.mean()),rmse=float(e.square().mean().sqrt()))
                    print('arm',k,b,arm,'mae',float(e.mean()),'seconds',round(time.perf_counter()-tic,2),flush=True)
                maps,err=probe.finish(valid)
                np.savez(path,**maps)
                block.update(sha=sha(path),relative_l2_max=err[0],sum_error_max=err[1],schedule=meta['schedule'],
                             checks=len(probe.validation),peak_gib=torch.cuda.max_memory_allocated()/2**30)
                save(info,block)
            meta['blocks'].append(block)
            with np.load(path,allow_pickle=False) as archive:results.append(dict(archive))
            print('block',k,b,valid,block['relative_l2_max'],block['peak_gib'],flush=True)
        x={field:np.concatenate([r[field] for r in results]) for field in results[0]}
        assert all(a.shape==(length,64,64) for a in x.values())
        for i,tag in enumerate(['full','face','lip']):
            x['mask_'+tag]=f[f'mask_{i}_0'].reshape(64,64).float().numpy()
        np.savez(k+'.npz',**x)
        meta['npz_sha']=sha(Path(k+'.npz'))
        save(k+'.json',meta)
        print('verified',k,length,flush=True)
    probe.close()
    save('done.json',dict(seconds=time.perf_counter()-start,capture_sha=sha(Path(__file__)),results={k:sha(Path(k+'.json')) for k in ('0036','0077')}))
if __name__=='__main__':main()

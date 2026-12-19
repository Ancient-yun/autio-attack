"""Matched full-utterance M/H/R/U/F optimization with frozen original-audio DDIM trajectories."""
import time,sys,random,math,hashlib
from pathlib import Path
import torch,numpy as np,soundfile as sf
import torch.nn.functional as F
from devlib import *
from render_dev import validate_gpu,face,waveform,INDICES
from gh200_video import get_net,Wav2VecModel,Wav2Vec2FeatureExtractor
from dev_core import Pilot,activate,snapshot,low_memory,grad_norm,mute
from hallo.models.mutual_self_attention import ReferenceAttentionControl
from harmonic_flow_bridge.bridge import HarmonicFlowBridge,predicted_clean,as_grid,flow_bridge_loss

def signal(path,n):
    x,sr=sf.read(path,always_2d=True,dtype='float32')
    assert sr==16000 and len(x)==n and np.isfinite(x).all()
    return torch.as_tensor(x.mean(1),device='cuda')

def atomic(obj,p):
    tmp=p.with_suffix('.partial')
    torch.save(obj,tmp)
    tmp.replace(p)

class Development(Pilot):
    def __init__(self,k):
        row=rows[k]
        self.clip=k
        self.out=Path("out")/k
        self.file,voc=waveform(k,'C')
        self.samples=int(row['samples'])
        self.frames=int(row['frames'])
        self.blocks=int(row['blocks16'])
        self.pad=self.blocks*16-self.frames
        assert 0<=self.pad<16 and math.ceil(self.samples/640)==self.frames
        self.x=signal(self.file,self.samples)
        self.vocal=signal(voc,self.samples)
        self.cfg=read('config.json')
        self.donor=face(row['donor'])
        self.net,self.pipe,_=get_net(BASE/'hallo',self.cfg)
        self.encoder=Wav2VecModel.from_pretrained(str(BASE),local_files_only=True).eval().requires_grad_(False).cuda()
        self.norm=Wav2Vec2FeatureExtractor.from_pretrained(str(BASE),local_files_only=True)
        assert all(not p.requires_grad for mod in (self.encoder,self.pipe.vae,self.net) for p in mod.parameters())
        self.version={p:sha(p) for p in ['input_hashes.json','fit_hashes.json','render_hashes.json','protocol.json','config.json','mute_core.py','harmonic_flow_bridge/bridge.py','harmonic_flow_bridge/harmonic.py']}
        self.version.update(clean=sha(self.file),vocal=sha(voc),donor=sha(Path('prep')/row['donor']/'face.safetensors'))
        for name in ['fit_hashes.json','render_hashes.json']:
            for f,h in read(name).items(): assert sha(f)==h,f
        self.indices=(torch.arange(16*self.blocks,device='cuda')[:,None]+torch.arange(-2,3,device='cuda')[None,:]).clamp(0,16*self.blocks-1)
        ReferenceAttentionControl(self.net.denoising_unet,do_classifier_free_guidance=True,mode='read',batch_size=1,fusion_blocks='full')
        self.layers=snapshot(self.net.denoising_unet)
        self.trajectory=[]
        self.cache_blocks(row)
        self.prepare_mute()
        self.pipe.vae.cpu()
        torch.cuda.empty_cache()
        generator=torch.Generator(device='cuda').manual_seed(42)
        x0=(torch.rand(self.x.shape,device='cuda',generator=generator)*2-1)*.004
        self.initial=(self.x+x0).clamp(-1,1)-self.x
        self.plan=[(i%self.blocks,INDICES[(i//self.blocks+i%self.blocks)%4]) for i in range(50)]
        self.probes=[(b,INDICES[b%4]) for b in range(self.blocks)]
        self.common=dict(clip=k,donor=row['donor'],frames=self.frames,samples=self.samples,blocks=self.blocks,
            initial_sha=hashlib.sha256(self.initial.cpu().numpy().tobytes()).hexdigest(),version=self.version,
            seed=42,steps=40,updates=50,kl=5,stft=5,epsilon=.004,alpha=.0002,actual_bound=.003999,
            fixed_frame=self.fixed[0],fixed_t=int(self.fixed[2][0]),schedule=self.plan,probe=self.probes)
        save(self.out/'fit-config.json',self.common)
        log('fit_ready',clip=k,frames=self.frames,blocks=self.blocks,allocated_gib=torch.cuda.memory_allocated()/2**30)

    @torch.no_grad()
    def cache_blocks(self,row):
        region=(self.donor['mask_2_0'].reshape(64,64).cuda()>=.5)
        assert 0<region.sum()<4096
        cross=torch.tensor([[0,1,0],[1,0,1],[0,1,0]],device='cuda',dtype=torch.float32)[None,None]
        boundary=(F.conv2d(region[None,None].float(),cross,padding=1)[0,0]>0)&~region
        assert boundary.any()
        count=0
        for b in range(self.blocks):
            d=torch.load(self.out/'cache'/f"{b:02d}.pt",weights_only=True)
            assert d['seed']==42 and d['clip']==self.clip and d['subject']==row['donor'] and d['src']==sha(self.file)
            assert d['index']==b and d['valid']==min(self.frames-16*b,16)
            assert len(d['banks'])==len(self.layers) and set(d['states'])==set(INDICES)
            valid=torch.arange(16,device='cuda')<d['valid']
            if b==0:valid[0]=False
            mask=region[None]&valid[:,None,None]
            bridge=HarmonicFlowBridge(d['clean'],mask,temporal_weight=0.,preserve_first=False,tolerance=1e-5,max_iterations=2000)
            assert torch.equal(bridge.solution.active_mask[0],mask) and bridge.solution.residual<=1e-5
            count+=int(valid.sum())
            grid=as_grid(d['clean'])[0]
            mean=grid[:,boundary,:].mean(dim=1)
            d['uniform']=mean[:,None,None,:].expand_as(grid)[mask]
            d['fb']=bridge
            self.trajectory.append(d)
            log('endpoint',clip=self.clip,block=b,frames=int(valid.sum()),rows=int(mask.sum()),residual=bridge.solution.residual)
        assert count==self.frames-1

    def embed(self,s,b):
        # Match the audio processor. It normalizes the full utterance before padding.
        z=((s-s.mean())*torch.rsqrt(s.var(unbiased=False)+1e-7))[None]
        ref=self.norm(s.detach().cpu().numpy(),sampling_rate=16000,return_tensors="pt").input_values.cuda()
        assert (ref-z.detach()).abs().max()<2e-5
        x=F.pad(ref+(z-z.detach()),(0,self.pad*640))
        encoded=self.encoder(x,seq_len=self.blocks*16,output_hidden_states=True)
        emb=torch.stack(encoded.hidden_states[1:],dim=2)
        assert emb.shape==(1,self.blocks*16,12,768)
        return self.net.audioproj(emb[:,self.indices[16*b:16*b+16]].half())

    def term(self,delta,b,j,arm):
        d=self.trajectory[b]
        activate([(m,fn,bank) for (m,fn,_),bank in zip(self.layers,d['banks'],strict=True)])
        inp,t=d['states'][j]
        cond=self.embed(self.vocal+delta,b)
        audio=torch.cat([torch.zeros_like(cond),cond])
        alpha=self.pipe.scheduler.alphas_cumprod[t.item()].float().to(inp.device)
        with low_memory(self.net.denoising_unet):
            u,c=self.net.denoising_unet(inp,t,audio_embedding=audio,**d['kw'])[0].float().chunk(2)
        fb=d['fb']
        y=as_grid(predicted_clean(inp[:1],u+3.5*(c-u),alpha,'ddim_v'))[fb.solution.active_mask]
        if arm=='R':
            v=F.normalize(y.float(),dim=-1)-F.normalize(fb.clean_rows.float(),dim=-1)
            return -(0.5*v.square().sum(-1)+1e-6).log().mean()
        return flow_bridge_loss(y,fb.clean_rows,d['uniform'] if arm=='U' else fb.erased_rows)

    def spectral(self,d):
        delta=d.detach().requires_grad_(True)
        a=self.audio+delta[None]/self.sd
        loss=5*mute._forward_stft_mask_consistency_loss(a,self.audio,self.keep,self.window)
        g,=torch.autograd.grad(loss,delta)
        assert torch.isfinite(g).all()
        return g,loss.item()

    def optimize_arm(self,a):
        folder=self.out/a
        folder.mkdir(exist_ok=True)
        state=folder/'state.pt'
        d=self.initial.clone()
        weight=read(self.out/'H'/'result.json')['weight'] if a=='F' else None
        start=0
        if state.exists():
            prev=torch.load(state,weights_only=True,map_location='cpu')
            assert prev['common']==self.common and prev['arm']==a
            start,weight,d=prev['update'],prev['weight'],prev['delta'].cuda()
        for i in range(start,50):
            tic=time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            g,loss=self.spectral(d) if a=='F' else self.base_gradient(d,i)
            b,j=self.plan[i]
            stats=dict(clip=self.clip,arm=a,update=i+1,base=loss,base_rms=float(g.float().square().mean().sqrt()))
            if a!='M':
                x=d.detach().requires_grad_(True)
                term=self.term(x,b,j,a)
                grad,=torch.autograd.grad(term*16,x)
                grad=grad.float()/16
                rms=grad_norm(grad)
                if weight is None:weight=grad_norm(g)/(rms+1e-12)
                assert weight>0 and math.isfinite(weight)
                g=g+weight*grad
                record=self.trajectory[b]
                stats.update(block=b,index=j,timestep=int(record['states'][j][1]),
                    valid_rows=record['fb'].clean_rows.shape[0],bridge=term.item(),bridge_rms=rms,weight=weight)
                del x,term,grad
            grad_norm(g)
            d=(d-.0002*g.sign()).clamp(-.003999,.003999)
            d=(self.x+d).clamp(-1,1)-self.x
            if i+1 in (1,5,10,25,50):
                p=folder/f"{i+1:03d}.wav"
                sf.write(p,(self.x+d).cpu().numpy(),16000,subtype='FLOAT')
                actual=signal(p,self.samples)-self.x
                assert actual.abs().max()<=.004
                stats['sha']=sha(p)
            torch.cuda.synchronize()
            stats.update(seconds=time.monotonic()-tic,linf=d.abs().max().item(),peak_gib=torch.cuda.max_memory_allocated()/2**30)
            save(folder/f"{i+1:03d}.json",stats)
            atomic(dict(common=self.common,arm=a,update=i+1,weight=weight,delta=d.cpu()),state)
            log('update',**stats)
        assert sha(folder/'050.wav')==read(folder/'050.json')['sha']
        with torch.no_grad():
            scores=[self.term(d,b,j,'H').item() for b,j in self.probes]
        save(folder/'result.json',dict(arm=a,completed=50,sha=sha(folder/'050.wav'),weight=weight,probe=scores))
        log('arm_complete',clip=self.clip,arm=a,weight=weight,probe_mean=sum(scores)/len(scores))

def main():
    k=sys.argv[1]
    assert k in slots[where()]
    validate_gpu()
    model=Development(k)
    for a in ('H','M','R','U','F'):
        model.optimize_arm(a)
        if a=='H':
            with torch.no_grad():
                before=[model.term(torch.zeros_like(model.x),b,j,'H').item() for b,j in model.probes]
            save(model.out/'original-probe.json',before)
    log("fit_complete",clip=k,updates=250)
if __name__=="__main__":main()

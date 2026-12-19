"""One 16-frame MUTE + harmonic-bridge probe on a MyKSC MIG instance."""
from pathlib import Path
import argparse, csv, gc, hashlib, json, math, os, random, subprocess, time
from contextlib import contextmanager
from types import SimpleNamespace as NS

import numpy as np
import soundfile as sf
import torch
from torch.utils.checkpoint import checkpoint
from safetensors.torch import load_file
from diffusers import DDIMScheduler
from gh200_video import get_net, Wav2VecModel, Wav2Vec2FeatureExtractor, mux
from hallo.models.mutual_self_attention import ReferenceAttentionControl
from harmonic_flow_bridge.bridge import HarmonicFlowBridge
import mute_core as mute

BASE = Path(__file__).resolve().parent
DATA = Path(os.environ["FB_DATA"])
WEIGHTS = Path(os.environ["FB_WEIGHTS"])
SEED = 42
STEPS = (8,16,24,32)
torch.set_num_threads(2)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

def log(stage, **values):
    print(json.dumps(dict(stage=stage, time=time.time(), **values), allow_nan=False),flush=True)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def save_json(path, row):
    temp=path.with_suffix(".partial")
    temp.write_text(json.dumps(row,indent=2,allow_nan=False))
    temp.replace(path)

def load_wave(path):
    wav,sr = sf.read(path,dtype="float32",always_2d=True)
    if sr!=16000 or len(wav)!=10240 or not np.isfinite(wav).all():
        raise ValueError("Expected a 16 frame 16 kHz signal")
    return torch.as_tensor(wav.mean(1),device="cuda")

def grad_norm(g):
    if not torch.isfinite(g).all() or not g.abs().max().item():
        raise RuntimeError("Zero or nonfinite waveform gradient")
    return g.float().square().mean().sqrt().item()

@contextmanager
def low_memory(model):
    # Recompute individual layers. Replaying an entire up-block exhausted 1g.24gb.
    old=[]
    def wrap(fn):
        def run(*args,**kwargs):
            return checkpoint(fn,*args,use_reentrant=False,preserve_rng_state=False,**kwargs)
        return run
    try:
        for block in [*model.down_blocks,model.mid_block,*model.up_blocks]:
            for name in ("resnets","attentions","audio_modules","motion_modules","upsamplers","downsamplers"):
                for mod in getattr(block,name,None) or ():
                    if mod is not None:
                        old.append((mod,mod.forward))
                        mod.forward=wrap(mod.forward)
        yield
    finally:
        for mod,fn in old:
            mod.forward=fn

def activate(layers):
    for mod,fn,bank in layers:
        mod.forward=fn
        mod.bank=list(bank)

def snapshot(model):
    return [(m,m.forward,list(m.bank)) for m in model.modules() if hasattr(m,'bank')]

class Pilot:
    def __init__(self, clip, out):
        row=next(r for r in csv.DictReader((BASE/"clips.csv").open(encoding="utf-8-sig")) if r["clip"]==clip)
        if row["stage"]!="probe" or row["donor"]==clip:
            raise ValueError("Only the four paired technical probes are enabled")
        self.clip,self.out=clip,out
        spec=json.loads((BASE/"protocol.json").read_text())
        assert sha(DATA/"config.json")==spec["source_sha256"]["visual-a40-pgd200-01/data/config.json"]
        self.cfg=json.loads((DATA/"config.json").read_text())
        assert self.cfg["inference_steps"]==40 and self.cfg["cfg_scale"]==3.5
        assert self.cfg["noise_scheduler_kwargs"]["prediction_type"]=="v_prediction"
        assert self.cfg["data"]["n_sample_frames"]==16 and self.cfg["data"]["n_motion_frames"]==2
        self.file=DATA/clip/"clean.wav"
        assert sha(self.file)==row["experiment_wav_sha256"]
        for who,col in [(clip,"eval_png_sha256"),(row['donor'],"donor_png_sha256")]:
            info=json.loads((DATA/who/"input.json").read_text())
            assert info["portrait_sha"]==row[col] and sha(DATA/who/"face.safetensors")==info["face_sha"]
        self.donor=load_file(str(DATA/row["donor"]/"face.safetensors"))
        self.face=load_file(str(DATA/clip/"face.safetensors"))
        self.x=load_wave(self.file)
        self.vocal=load_wave(DATA/clip/"vocals.wav")
        log("input",clip=clip,donor=row["donor"],wave=sha(self.file),seed=SEED,frames=16)
        self.net,self.pipe,_=get_net(WEIGHTS/"hallo",self.cfg)
        self.encoder=Wav2VecModel.from_pretrained(str(WEIGHTS),local_files_only=True).eval().requires_grad_(False).cuda()
        self.norm=Wav2Vec2FeatureExtractor.from_pretrained(str(WEIGHTS),local_files_only=True)
        self.indices=(torch.arange(16,device="cuda")[:,None]+torch.arange(-2,3,device="cuda")[None,:]).clamp(0,15)
        assert all(not p.requires_grad for m in (self.encoder,self.pipe.vae,self.net) for p in m.parameters())
        self.states={}

    def embed(self,s):
        z=((s-s.mean())*torch.rsqrt(s.var(unbiased=False)+1e-7))[None]
        ref=self.norm(s.detach().cpu().numpy(),sampling_rate=16000,return_tensors="pt").input_values.cuda()
        assert (ref-z.detach()).abs().max()<2e-5
        y=self.encoder(ref+(z-z.detach()),seq_len=16,output_hidden_states=True)
        emb=torch.stack(y.hidden_states[1:],dim=2)
        assert emb.shape==(1,16,12,768)
        return self.net.audioproj(emb[:,self.indices].half())

    @torch.no_grad()
    def render(self,face,s,source,dest,cache=False):
        start=time.monotonic()
        projected=self.embed(s)
        masks=[[face[f"mask_{i}_{j}"].repeat(16,1) for j in range(4)] for i in range(3)]
        calls=[]
        def pre(mod,args,kw):
            i=len(calls)
            calls.append(int(args[1]))
            if cache and i in STEPS:
                self.states[i]=(args[0].detach().clone(),args[1].detach().clone())
                if i==STEPS[0]:
                    self.kw={k:v for k,v in kw.items() if k!="audio_embedding"}
                    self.cfg_layers=snapshot(mod)
                    assert self.cfg_layers and any(b for _,_,b in self.cfg_layers)
        def done(i,t,z):
            if cache and i==39:
                self.clean=z.detach().clone().float()
        handle=self.net.denoising_unet.register_forward_pre_hook(pre,with_kwargs=True)
        try:
            frames=self.pipe(ref_image=face['pixels'][None].repeat(3,1,1,1)[None],
                audio_tensor=projected,face_emb=face["face"],face_mask=face["region"][None],
                pixel_values_full_mask=masks[0],pixel_values_face_mask=masks[1],pixel_values_lip_mask=masks[2],
                width=512,height=512,video_length=16,num_inference_steps=40,guidance_scale=3.5,
                generator=torch.manual_seed(SEED),callback=done,
                motion_scale=[self.cfg[k+"_weight"] for k in ("pose","face","lip")]).videos
        finally:
            handle.remove()
        assert len(calls)==40 and tuple(frames.shape)==(1,3,16,512,512) and torch.isfinite(frames).all()
        arr=np.clip(frames[0].permute(1,2,3,0).cpu().numpy()*255,0,255).astype('uint8')
        mux(arr,source,dest,Path(os.environ["FB_FFMPEG"]))
        log("render",file=dest.name,seconds=time.monotonic()-start,src_sha=sha(source),output_sha=sha(dest),steps=40)
        del frames
        torch.cuda.empty_cache()

    def donor_cache(self):
        path=self.out/"donor.pt"
        signature=[sha(self.file),sha(self.file.parent/"vocals.wav"),sha(DATA/"config.json"),sha(BASE/"clips.csv"),SEED]
        if path.is_file():
            d=torch.load(path,weights_only=True)
            assert d["signature"]==signature and d["video"]==sha(self.out/"cache.mp4")
            self.clean,self.states,self.kw=d["clean"],d["states"],d["kw"]
            ReferenceAttentionControl(self.net.denoising_unet,do_classifier_free_guidance=True,
                                      mode="read",batch_size=1,fusion_blocks="full")
            self.cfg_layers=[(m,fn,b) for (m,fn,_),b in zip(snapshot(self.net.denoising_unet),d["banks"],strict=True)]
            log("reloaded",file=path.name)
        else:
            self.render(self.donor,self.vocal,self.file,self.out/"cache.mp4",True)
            tmp=path.with_suffix(".tmp")
            torch.save(dict(signature=signature,video=sha(self.out/"cache.mp4"),clean=self.clean,
                         states=self.states,kw=self.kw,banks=[b for _,_,b in self.cfg_layers]),tmp)
            tmp.replace(path)
        mask=self.donor['mask_2_0'].reshape(1,64,64).cuda()>=.5
        assert 0<mask.sum()<mask.numel()
        self.fb=HarmonicFlowBridge(self.clean,mask.repeat(16,1,1),temporal_weight=0.,tolerance=1e-5)
        assert self.fb.clean_rows.shape[0]==15*mask.sum().item()
        assert not torch.equal(self.fb.clean_rows,self.fb.erased_rows)
        assert set(self.states)==set(STEPS)
        np.save(self.out/"lip_mask.npy",mask.cpu().numpy())
        log("endpoint",rows=self.fb.clean_rows.shape[0],residual=self.fb.solution.residual,
            ts=[int(self.states[j][1]) for j in STEPS])

    def prepare_mute(self):
        torch.manual_seed(SEED)
        random.seed(SEED)
        net=self.net
        def ref(model,mode):
            return ReferenceAttentionControl(model,do_classifier_free_guidance=False,mode=mode,fusion_blocks="full")
        w=ref(net.reference_unet,"write")
        r=ref(net.denoising_unet,"read")
        self.kl_layers=snapshot(net.denoising_unet)
        model=mute.Net(net.reference_unet,net.denoising_unet,net.face_locator,w,r,net.imageproj,net.audioproj).eval()
        self.audio=self.norm(self.x.cpu().numpy(),sampling_rate=16000,return_tensors="pt").input_values.cuda()
        self.sd=math.sqrt(float(np.var(self.x.cpu().numpy(),dtype=np.float64))+1e-7)
        self.mu=self.audio.mean().detach()
        self.sigma=torch.sqrt(self.audio.var()+1e-7).detach()
        self.keep,self.window,_=mute._build_stft_mask(self.audio)
        self.model=NS(net=model,weight_dtype=torch.float16,clip_length=1,seq_len=16,
            cfg=NS(data=NS(n_motion_frames=2)),vae=self.pipe.vae,denoising_unet=net.denoising_unet,
            imageproj=net.imageproj,only_last_features=False,wav2vec_model=self.encoder,
            min_timesteps=200,max_timesteps=300,load_audio=lambda _:self.audio,
            train_noise_scheduler=DDIMScheduler(**dict(self.cfg["noise_scheduler_kwargs"],beta_schedule="scaled_linear")))
        f=self.donor
        batch=dict(image=f["pixels"].cuda(),face_region=f["region"].cuda(),face_emb=f["face"].cuda())
        for i,label in enumerate(("full","face","lip")):
            batch[label+"_mask"]=[f[f"mask_{i}_{j}"] for j in range(4)]
        mute.cache_image_features(self.model,batch)
        self.target,self.N=mute._compute_kl_target(self.model,str(self.file),batch["lip_mask"],200,"cuda")
        assert torch.isfinite(self.target).all()
        self.fixed=mute._prepare_fixed_unet_inputs(self.model,self.audio,self.mu,self.sigma)
        log("mute_target",N=self.N,frame=self.fixed[0],t=int(self.fixed[2][0]))

    def base_gradient(self,delta,k):
        d=delta.detach().requires_grad_(True)
        a=self.audio+d[None]/self.sd
        hook=None
        if k<2:
            activate(self.kl_layers)
            hook=mute.LipAttnWeightHook(self.net.denoising_unet)
        try:
            if k<2:
                loss,_=mute.forward_kl(self.model,a,hook,self.target,self.N,*self.fixed,self.mu,self.sigma)
            else:
                loss=mute.forward_framewise_embedding_loss(self.model,a,self.audio,self.mu,self.sigma)
            spec=mute._forward_stft_mask_consistency_loss(a,self.audio,self.keep,self.window)
            total=loss+5*spec
            grad,=torch.autograd.grad(total,d)
            grad_norm(grad)
            return grad,total.item()
        finally:
            if hook:
                hook.remove()
                self.model.net.reference_control_reader.clear()
                self.model.net.reference_control_writer.clear()

    def term(self,delta,k):
        activate(self.cfg_layers)
        inp,t=self.states[STEPS[k%4]]
        cond=self.embed(self.vocal+delta)
        audio=torch.cat([torch.zeros_like(cond),cond])
        a=self.pipe.scheduler.alphas_cumprod[t.item()].float().to(inp.device)
        with low_memory(self.net.denoising_unet):
            u,c=self.net.denoising_unet(inp,t,audio_embedding=audio,**self.kw)[0].float().chunk(2)
        return self.fb.term(inp[:1],u+3.5*(c-u),a,"ddim_v")

    @torch.no_grad()
    def bank(self,delta):
        return [self.term(delta,k).item() for k in range(4)]

    def optimize(self,arm,stop):
        folder=self.out/arm
        folder.mkdir(exist_ok=True)
        statefile=folder/"state.pt"
        init=torch.Generator(device="cuda").manual_seed(SEED)
        d=(2*torch.rand(self.x.shape,generator=init,device="cuda")-1)*.004
        d=(self.x+d).clamp(-1,1)-self.x
        k=0
        weight=None
        if statefile.exists():
            state=torch.load(statefile,map_location="cpu",weights_only=True)
            assert state["clip"]==self.clip and state["arm"]==arm and state["version"]==sha(BASE/"integrity.json")
            k,d,weight=state["step"],state["delta"].cuda(),state["weight"]
        while k<stop:
            torch.cuda.synchronize()
            t0=time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            g,loss=self.base_gradient(d,k)
            stats=dict(arm=arm,update=k+1,base=loss,base_rms=grad_norm(g))
            if arm=="H":
                if k==0:
                    log("bridge_start",allocated=torch.cuda.memory_allocated()/2**30)
                with torch.enable_grad():
                    x=d.detach().requires_grad_(True)
                    term=self.term(x,k)
                    grad,=torch.autograd.grad(term*16,x)
                    grad=grad.float()/16
                rms=grad_norm(grad)
                if weight is None:
                    weight=grad_norm(g)/(rms+1e-12)
                    with torch.no_grad():
                        direction=grad.sign()*1e-5
                        stats["finite_difference"]=float(self.term(d+direction,k)-self.term(d-direction,k))
                        stats["linear_prediction"]=float(2*(direction*grad).sum())
                stats.update(bridge_rms=rms,bridge=term.item(),weight=weight,ddim_index=STEPS[k%4])
                g=g+weight*grad
                del x,term,grad
            grad_norm(g)
            d=(d-.0002*g.sign()).clamp(-.003999,.003999)
            d=(self.x+d).clamp(-1,1)-self.x
            k+=1
            if k in (1,5,10,20):
                dest=folder/f"{k:03d}.wav"
                sf.write(dest,(self.x+d).cpu().numpy(),16000,subtype="FLOAT")
                assert (load_wave(dest)-self.x).abs().max()<=.004
                stats.update(sha=sha(dest))
            tmp=folder/"state.tmp"
            torch.save(dict(clip=self.clip,arm=arm,step=k,delta=d.cpu(),weight=weight,version=sha(BASE/"integrity.json")),tmp)
            tmp.replace(statefile)
            torch.cuda.synchronize()
            stats.update(seconds=time.monotonic()-t0,linf=d.abs().max().item(),peak_gib=torch.cuda.max_memory_allocated()/2**30)
            log("post_update",**stats)
        if arm=="H":
            log("held_states",completed=k,original=self.bank(torch.zeros_like(d)),updated=self.bank(d))
        return k

def run():
    p=argparse.ArgumentParser()
    p.add_argument("clip",choices=("0063","0072","0031","0032"))
    p.add_argument("mode",choices=("one","fit","verify"))
    args=p.parse_args()
    assert torch.cuda.device_count()==1
    info=subprocess.check_output(["nvidia-smi","-L"],text=True)
    card=torch.cuda.get_device_properties(0)
    assert "MIG" in info and 19*2**30<=card.total_memory<=26*2**30, "Expected one MyKSC 1g.24gb MIG device"
    log("gpu",device=card.name,memory_gib=card.total_memory/2**30,torch=str(torch.__version__))
    out=BASE/"out"/args.clip
    out.mkdir(exist_ok=True,parents=True)
    model=Pilot(args.clip,out)
    if args.mode=="verify":
        for arm in ("M","H"):
            model.render(model.face,load_wave(out/arm/"vocals.wav"),out/arm/"020.wav",out/(arm+".mp4"))
        return
    if not (out/"C.mp4").is_file():
        model.render(model.face,model.vocal,model.file,out/"C.mp4")
    model.donor_cache()
    model.prepare_mute()
    model.pipe.vae.cpu()
    torch.cuda.empty_cache()
    model.optimize("H",1 if args.mode=="one" else 20)
    if args.mode=="fit":
        model.optimize("M",20)
    log("finished",mode=args.mode,clip=args.clip)

if __name__=="__main__":
    run()

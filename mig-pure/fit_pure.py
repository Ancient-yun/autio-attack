"""P arm. Only the harmonic bridge derivative enters the waveform update."""
import hashlib
import math
import sys
import time

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from devlib import BASE, SPEC, rows, slots, where, read, save, sha, log
from render_dev import validate_gpu, face, waveform, INDICES
from gh200_video import get_net, Wav2VecModel, Wav2Vec2FeatureExtractor
from hallo.models.mutual_self_attention import ReferenceAttentionControl
from harmonic_flow_bridge.bridge import HarmonicFlowBridge, predicted_clean, as_grid, flow_bridge_loss
from bridge_runtime import activate, snapshot, low_memory, grad_norm
from pathlib import Path


def signal(file, n):
    data, rate = sf.read(file, always_2d=True, dtype='float32')
    assert rate == 16000 and len(data) == n and np.isfinite(data).all()
    return torch.as_tensor(data.mean(1), device='cuda')


class Pure:
    arm = 'P'

    def __init__(self, k):
        assert SPEC['arms'] == [self.arm]
        self.clip = k
        row = rows[k]
        self.out = Path('out') / k
        self.frames = int(row['frames'])
        self.blocks = int(row['blocks16'])
        self.samples = int(row['samples'])
        self.pad = 16 * self.blocks - self.frames
        assert 0 <= self.pad < 16 and math.ceil(self.samples / 640) == self.frames
        self.file, voc = waveform(k, 'C')
        self.x = signal(self.file, self.samples)
        self.vocal = signal(voc, self.samples)
        self.donor = face(row['donor'])
        self.net, self.pipe, _ = get_net(BASE / 'hallo', read('config.json'))
        self.encoder = Wav2VecModel.from_pretrained(str(BASE), local_files_only=True).eval().requires_grad_(False).cuda()
        self.norm = Wav2Vec2FeatureExtractor.from_pretrained(str(BASE), local_files_only=True)
        assert all(not p.requires_grad for mod in (self.encoder, self.pipe.vae, self.net) for p in mod.parameters())
        self.indices = (torch.arange(16*self.blocks, device='cuda')[:,None] +
                        torch.arange(-2, 3, device='cuda')[None,:]).clamp(0, 16*self.blocks-1)
        ReferenceAttentionControl(self.net.denoising_unet, do_classifier_free_guidance=True,
                                  mode='read', batch_size=1, fusion_blocks='full')
        self.layers = snapshot(self.net.denoising_unet)
        self.pipe.vae.cpu()
        torch.cuda.empty_cache()
        self.trajectory = []
        self.cache_blocks(row)
        rng = torch.Generator(device='cuda').manual_seed(42)
        noise = (torch.rand(self.x.shape, device='cuda', generator=rng)*2-1)*.004
        self.initial = (self.x + noise).clamp(-1, 1) - self.x
        self.plan = [[i % self.blocks, INDICES[(i//self.blocks+i%self.blocks)%4]] for i in range(50)]
        self.probes = [[b, INDICES[b%4]] for b in range(self.blocks)]
        initial_sha = hashlib.sha256(self.initial.cpu().numpy().tobytes()).hexdigest()
        prev = read('references.json')[k]
        assert initial_sha == prev['initial_sha'] and sha(voc) == prev['vocal']
        version = {p: sha(p) for p in ['protocol.json','source_hashes.json','config.json',
                                         'harmonic_flow_bridge/bridge.py','harmonic_flow_bridge/harmonic.py']}
        version.update(clean=sha(self.file), vocal=sha(voc), donor=sha(Path('prep')/row['donor']/'face.safetensors'))
        assert version['donor'] == prev['donor_sha']
        self.common = dict(clip=k, donor=row['donor'], frames=self.frames, samples=self.samples,
                           blocks=self.blocks, arm=self.arm, seed=42, steps=40, updates=50, loss='flow_bridge_only',
                           kl=0, embedding=0, stft=0, epsilon=.004, alpha=.0002, actual_bound=.003999,
                           initial_sha=initial_sha, version=version, schedule=self.plan, probe=self.probes)
        self.common.update(self.extra_metadata())
        config = self.out/'fit-config.json'
        if config.exists():
            assert read(config) == self.common, 'Refusing to mix different fit configurations'
        else:
            save(config, self.common)
        log('fit_ready', clip=k, blocks=self.blocks, indices=INDICES, loss=self.common['loss'])

    def extra_metadata(self):
        return {}

    @torch.no_grad()
    def read_block(self, path, subject, b):
        d = torch.load(path, weights_only=True)
        assert d['seed'] == 42 and d['clip'] == self.clip and d['subject'] == subject
        assert d['src'] == sha(self.file) and d['index'] == b and d['valid'] == min(self.frames-16*b, 16)
        assert len(d['banks']) == len(self.layers) and set(d['states']) == set(INDICES)
        ts = [int(d['states'][i][1].item()) for i in INDICES]
        assert ts == [974, 924, 874, 824]
        return d

    @torch.no_grad()
    def load_block(self, path, subject, region, b):
        d = self.read_block(path, subject, b)
        valid = torch.arange(16, device='cuda') < d['valid']
        if b == 0:
            valid[0] = False
        mask = region[None] & valid[:,None,None]
        fb = HarmonicFlowBridge(d['clean'], mask, temporal_weight=0., preserve_first=False,
                                tolerance=1e-5, max_iterations=2000)
        assert torch.equal(fb.solution.active_mask[0], mask) and fb.solution.residual <= 1e-5
        d['fb'] = fb
        log('endpoint', clip=self.clip, subject=subject, block=b,
            timesteps=[int(d['states'][i][1]) for i in INDICES],
            rows=int(mask.sum()), residual=fb.solution.residual)
        return d

    @torch.no_grad()
    def cache_blocks(self, row):
        region = self.donor['mask_2_0'].reshape(64, 64).cuda() >= .5
        assert 0 < region.sum() < 4096
        count = 0
        for b in range(self.blocks):
            d = self.load_block(self.out/'cache'/f'{b:02d}.pt', row['donor'], region, b)
            count += d['valid'] - int(b == 0)
            self.trajectory.append(d)
        assert count == self.frames-1

    def embed(self, s, b):
        z = ((s-s.mean()) * torch.rsqrt(s.var(unbiased=False)+1e-7))[None]
        ref = self.norm(s.detach().cpu().numpy(),sampling_rate=16000,return_tensors='pt').input_values.cuda()
        assert (ref-z.detach()).abs().max() < 2e-5
        x = F.pad(ref + (z-z.detach()), (0, self.pad*640))
        encoded = self.encoder(x, seq_len=self.blocks*16, output_hidden_states=True)
        emb = torch.stack(encoded.hidden_states[1:], dim=2)
        assert emb.shape == (1, self.blocks*16, 12, 768)
        return self.net.audioproj(emb[:,self.indices[16*b:16*b+16]].half())

    def loss(self, delta, b, j, data=None):
        d = self.trajectory[b] if data is None else data
        activate([(m,fn,bank) for (m,fn,_),bank in zip(self.layers,d['banks'],strict=True)])
        inp, t = d['states'][j]
        cond = self.embed(self.vocal+delta,b)
        audio = torch.cat([torch.zeros_like(cond),cond])
        alpha = self.pipe.scheduler.alphas_cumprod[t.item()].float().to(inp.device)
        with low_memory(self.net.denoising_unet):
            u,c = self.net.denoising_unet(inp,t,audio_embedding=audio,**d['kw'])[0].float().chunk(2)
        fb = d['fb']
        y = as_grid(predicted_clean(inp[:1],u+3.5*(c-u),alpha,'ddim_v'))[fb.solution.active_mask]
        return flow_bridge_loss(y,fb.clean_rows,fb.erased_rows)

    @torch.no_grad()
    def probe(self, delta):
        return [float(self.loss(delta,b,j)) for b,j in self.probes]

    def gradient(self, delta, b, j):
        x = delta.detach().requires_grad_(True)
        term = self.loss(x,b,j)
        g, = torch.autograd.grad(term*16,x)
        data = self.trajectory[b]
        return g.float()/16, dict(timestep=int(data['states'][j][1]), bridge=term.item(),
                                  valid_rows=data['fb'].clean_rows.shape[0])

    def optimize(self):
        folder = self.out/self.arm
        folder.mkdir(exist_ok=True)
        state = folder/'state.pt'
        d, start = self.initial.clone(), 0
        if state.exists():
            prev = torch.load(state, weights_only=True, map_location='cpu')
            assert prev['common'] == self.common and 0 <= prev['update'] <= 50
            start, d = prev['update'], prev['delta'].cuda()
        for i in range(start,50):
            tic = time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            b, j = self.plan[i]
            g, metrics = self.gradient(d,b,j)
            rms = grad_norm(g)
            d = (d-.0002*g.sign()).clamp(-.003999,.003999)
            d = (self.x+d).clamp(-1,1)-self.x
            stats = dict(clip=self.clip,arm=self.arm,update=i+1,block=b,index=j,
                         bridge_rms=rms,linf=float(d.abs().max()),**metrics)
            assert stats['linf'] <= .004 and rms > 0 and math.isfinite(rms)
            if i+1 in (1,5,10,25,50):
                p = folder/f'{i+1:03d}.wav'
                sf.write(p,(self.x+d).cpu().numpy(),16000,subtype='FLOAT')
                assert (signal(p,self.samples)-self.x).abs().max() <= .004
                stats['sha'] = sha(p)
            torch.cuda.synchronize()
            stats.update(seconds=time.monotonic()-tic,peak_gib=torch.cuda.max_memory_allocated()/2**30)
            save(folder/f'{i+1:03d}.json', stats)
            tmp = state.with_suffix('.partial')
            torch.save(dict(common=self.common,update=i+1,delta=d.cpu()),tmp)
            tmp.replace(state)
            log('update',**stats)
            del g
        assert sha(folder/'050.wav') == read(folder/'050.json')['sha']
        save(folder/'result.json',dict(arm=self.arm,completed=50,sha=sha(folder/'050.wav'),
             probe=self.probe(d),probe_clean=self.probe(torch.zeros_like(d))))
        log('arm_complete',clip=self.clip,arm=self.arm,updates=50)


if __name__ == '__main__':
    k = sys.argv[1]
    assert k in slots[where()] and tuple(SPEC['bridge']['ddim_indices_zero_based']) == INDICES == (1,3,5,7)
    validate_gpu()
    Pure(k).optimize()

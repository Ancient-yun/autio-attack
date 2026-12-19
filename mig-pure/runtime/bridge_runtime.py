from contextlib import contextmanager
import torch
from torch.utils.checkpoint import checkpoint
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

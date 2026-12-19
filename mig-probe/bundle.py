"""Build a small private, offline source bundle for the user's four selected clips."""
from pathlib import Path
import ast
import hashlib
import io
import json
import tarfile
import zipfile
import sys

root = Path(__file__).resolve().parent
plan = root.parent / "flow-bridge-plan"
spec = json.loads((plan / "protocol.json").read_text(encoding="utf-8"))
src = Path.home() / "mute-local" / "MUTE" / "protect"
meta = spec["source_sha256"]
package = {}
def put(name, data, key=None):
    if isinstance(data, str):
        data = data.encode()
    if key and hashlib.sha256(data).hexdigest() != meta[key]:
        raise ValueError(f"Source mismatch: {key}")
    if name.endswith(".py"):
        compile(data, name, "exec")
    package[name] = data

def extract(filename, wanted, class_method=None):
    source = (src / filename).read_bytes()
    key = "MUTE/protect/" + filename
    if key in meta and hashlib.sha256(source).hexdigest() != meta[key]:
        raise ValueError(key)
    tree = ast.parse(source)
    lines = source.decode("utf-8-sig").splitlines()
    out = []
    for n in tree.body:
        if class_method and isinstance(n, ast.ClassDef) and n.name=="HalloNet":
            n = next(m for m in n.body if getattr(m, "name", None)==class_method)
            import textwrap
            out.append(textwrap.dedent("\n".join(lines[n.lineno-1:n.end_lineno])))
        elif getattr(n, "name", "") in wanted:
            out.append("\n".join(lines[n.lineno-1:n.end_lineno]))
        elif isinstance(n, ast.Assign) and filename=="protect_audio.py":
            name = getattr(n.targets[0], "id", "")
            if name.startswith("_STFT_") or name in ["_EPSILON","_SCORE","_TARGET_ATTN_SOFTMAX_ALPHA"]:
                out.append(ast.get_source_segment(source.decode("utf-8-sig"),n))
    return "\n\n".join(out)

header = '''from __future__ import annotations
import math, random, gc, torch
from torch import nn
import torch.nn.functional as F
from einops import rearrange,repeat
from hallo.models.attention import AudioTemporalBasicTransformerBlock
def cprint(message, *args): print(message, flush=True)
def _save_gt_and_target_attn_vis(*args): pass
'''
# Reuse the upstream MUTE functions with precomputed images, without its other CLI dependencies.
parts=[header,
       extract("protect_hallo.py", {"Net","process_audio_emb"},"cache_image_features"),
       extract("audio_loss.py", {"_AttentionWeightCapture","LipAttnWeightHook","compute_target_attn_map",
               "_get_temporal_audio_emb_seq","forward_framewise_embedding_loss","_audio_condition_for_unet","forward_kl"}),
       extract("protect_audio.py", {"_prepare_fixed_unet_inputs","_compute_kl_target","_build_stft_mask",
               "_forward_stft_mask_consistency_loss"})]
put("mute_core.py","\n\n".join(parts))
put("visualize_lip_attn.py", (src/"visualize_lip_attn.py").read_bytes())
put("MUTE-LICENSE", (src.parent/"LICENSE").read_bytes())
put("MUTE-NOTICE", (src.parent/"NOTICE").read_bytes())
with zipfile.ZipFile(sys.argv[1]) as z:
    for f in ("bridge.py","harmonic.py"):
        n = "harmonic-flow-bridge/src/harmonic_flow_bridge/" + f
        put("harmonic_flow_bridge/"+f, z.read(n), "zip/"+n)
put("harmonic_flow_bridge/__init__.py","")
for filename in ["pilot.py","launch.sh","prepare.sh","verify.py"]:
    put(filename,(root/filename).read_bytes().replace(b"\r\n",b"\n"))
for filename in ["clips.csv","protocol.json"]:
    put(filename,(plan/filename).read_bytes())
put('integrity.json', json.dumps({k:hashlib.sha256(v).hexdigest() for k,v in package.items()}, indent=2))
out = Path(sys.argv[2])
with tarfile.open(out, "w:gz") as tar:
    for name, data in package.items():
        info=tarfile.TarInfo(name)
        info.size=len(data)
        info.mode=0o700 if name.endswith(".sh") else 0o600
        tar.addfile(info,io.BytesIO(data))
print(len(package),out.stat().st_size,hashlib.sha256(out.read_bytes()).hexdigest())

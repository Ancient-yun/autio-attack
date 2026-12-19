import torch, numpy as np, cv2, sys
from devlib import *
from safetensors.torch import save_file
from face_processor import ImageProcessor
import face_processor as fp
assert not torch.cuda.is_available()
cv2.setNumThreads(1)
torch.set_num_threads(1)
for f,h in read('input_hashes.json').items():assert sha(f)==h,f
for k,r in rows.items():
    clean(k)
    assert r['donor']!=k and rows[r['donor']]['eval_png_sha256']==r['donor_png_sha256']
for f,h in {'scrfd_10g_bnkps.onnx':'5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91','glintr100.onnx':'4ab1d6435d639628a6f3e5008dd4f929edf4c4124b1a7169e1048f9fef534cdf'}.items():
    assert sha(f)==h
    link=Path('pretrained_models/face_analysis/models')/f
    if not link.exists(): link.symlink_to(ROOT/f)
Face=fp.FaceAnalysis
def cpu(*a,**kw):
    kw['providers']=['CPUExecutionProvider']
    return Face(*a,**kw)
fp.FaceAnalysis=cpu
ip=ImageProcessor((512,512),'pretrained_models/face_analysis')
try:
    for k,r in rows.items():
        folder=Path('prep')/k
        folder.mkdir(exist_ok=True)
        image=Path('portraits')/(k+'.png')
        assert sha(image)==r['eval_png_sha256']
        pixels,region,emb,*masks=ip.preprocess(str(image),str(folder),read("config.json")["face_expand_ratio"])
        assert np.linalg.norm(emb)>0 and all(len(g)==4 for g in masks)
        d=dict(pixels=pixels,region=region,face=torch.tensor(emb.reshape(1,-1)))
        for i,group in enumerate(masks):
            for j,t in enumerate(group):d[f'mask_{i}_{j}']=t
        assert all(torch.isfinite(t).all() for t in d.values())
        assert (d["mask_2_0"]>=.5).any()
        p=folder/'face.safetensors'
        save_file({n:v.contiguous() for n,v in d.items()},str(p))
        save(folder/'face.json',dict(sha=sha(p),portrait=sha(image),lip_count=int((d["mask_2_0"]>=.5).sum())))
        log('face',clip=k)
finally:ip.close()

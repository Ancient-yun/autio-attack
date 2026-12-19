"""Offline compatibility check of SyncNet, detector and one saved trajectory."""
import os,sys,torch
from pathlib import Path
from devlib import *
assert not torch.cuda.is_available()
sys.path.insert(0,str(ROOT/'syncnet'))
from evaluate_syncnet import evaluate_video
from SyncNetModel import S
from detectors.s3fd.nets import S3FDNet
assert sha('weights/sfd_face.pth')=='d54a87c2b7543b64729c9a25eafd188da15fd3f6e02f0ecec76ae1b30d86c491'
assert sha('weights/syncnet_v2.model')=='961e8696f888fce4f3f3a6c3d5b3267cf5b343100b238e79b2659bff2c605442'
for name,model in [('syncnet_v2.model',S()),('sfd_face.pth',S3FDNet(device="cpu"))]:
    params=torch.load('weights/'+name,map_location='cpu',weights_only=True)
    expected=model.state_dict()
    assert all(k in params for k in expected if not k.endswith('num_batches_tracked'))
    model.load_state_dict(params,strict=True)
    print(name,len(params),'OK',flush=True)
d=torch.load('out/0036/cache/00.pt',map_location='cpu',weights_only=True)
print('cache',d['clip'],d['clean'].shape,len(d['banks']),list(d['kw']),list(d['states']))
assert d['clip']=='0036' and d['valid']==16
for k,r in rows.items():
    assert sha(clean(k))==read(Path('prep')/k/'separation.json')['input']
print('preflight ok')

"""Use MUTE's own evaluator with clean external audio first and the matching WAV second."""
from devlib import *
import sys,math,torch,cv2,tempfile
from types import SimpleNamespace
sys.path.insert(0,str(ROOT/'syncnet'))
from evaluate_syncnet import evaluate_video,SyncNetInstance,S3FD
assert sha("syncnet/evaluate_syncnet.py")==SPEC["source_sha256"]["MUTE/eval/syncnet/evaluate_syncnet.py"]
assert sha('weights/sfd_face.pth')=='d54a87c2b7543b64729c9a25eafd188da15fd3f6e02f0ecec76ae1b30d86c491'
assert sha('weights/syncnet_v2.model')=='961e8696f888fce4f3f3a6c3d5b3267cf5b343100b238e79b2659bff2c605442'
def main(k):
    assert k in slots[where()] and torch.cuda.device_count()==1
    cv2.setNumThreads(1)
    args=SimpleNamespace(batch_size=20,vshift=15,initial_model=str(ROOT/'weights/syncnet_v2.model'))
    net=SyncNetInstance()
    net.loadParameters(args.initial_model)
    det=S3FD(device='cuda')
    videos=ROOT/'out'/k
    q=read(videos/'quality.json')
    rec=videos/'syncnet.json'
    result=read(rec) if rec.exists() else {}
    for label in ('original','matching'):
        dest=result.setdefault(label,{})
        for a in SPEC['arms']:
            v=videos/(a+'.mp4')
            wav=clean(k) if label=='original' or a=='C' else videos/a/'050.wav'
            assert sha(v)==q[a]['video'] and sha(wav)==q['C' if label=='original' else a]['audio']
            if a in dest:
                assert dest[a]['video']==sha(v) and dest[a]['audio']==sha(wav)
                continue
            if label=='matching' and a=='C':
                dest[a]=result['original']['C']
            else:
                tmp=tempfile.mkdtemp(dir=ROOT/'cache',prefix='sync-'+k+'-'+a+'-')
                with torch.no_grad():
                    conf,offset=evaluate_video(str(v),net,det,args,tmp,audio_source=str(wav))
                assert conf is not None and math.isfinite(conf)
                dest[a]=dict(confidence=conf,offset=offset,video=sha(v),audio=sha(wav))
            save(rec,result)
            log('syncnet',clip=k,arm=a,mode=label,confidence=dest[a]['confidence'])
    assert len(result['original'])==len(result['matching'])==1
    (videos/'sync.ok').touch()
if __name__=='__main__':main(sys.argv[1])

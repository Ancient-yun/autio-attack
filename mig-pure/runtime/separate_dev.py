from devlib import *
import sys,subprocess,numpy as np,soundfile as sf,shutil
from audio_separator.separator import Separator
who=sys.argv[1]
arms=sys.argv[2]
ids=slots[who] if who in slots and arms=='C' and len(sys.argv)==3 else [who]
if len(sys.argv)>3: ids=sys.argv[3:]
assert all(k in rows for k in ids)
assert set(arms)<=set(SPEC['arms'])
cache=ROOT/'cache'/('sep-'+who)
cache.mkdir(parents=True,exist_ok=True)
model=ROOT/'sep_models'/'Kim_Vocal_2.onnx'
assert sha(model)=='ce74ef3b6a6024ce44211a07be9cf8bc6d87728cc852a68ab34eb8e58cde9c8b'
sep=Separator(output_dir=str(cache),output_single_stem='vocals',model_file_dir=str(model.parent))
sep.load_model(model.name)
assert sep.torch_device.type=='cpu'
for k in ids:
    for a in arms:
        folder=ROOT/'prep'/k if a=='C' else ROOT/'out'/k/a
        folder.mkdir(exist_ok=True,parents=True)
        p=clean(k) if a=='C' else folder/'050.wav'
        output=folder/'vocals.wav'
        info=folder/'separation.json'
        if info.exists() and sha(output)==read(info)['voice'] and sha(p)==read(info)['input']: continue
        orig,sr=sf.read(p)
        n=int(rows[k]['samples'])
        assert sr==16000 and orig.shape==(n,) and np.isfinite(orig).all()
        src=cache/(k+'_'+a+'.wav')
        shutil.copyfile(p,src)
        stem=cache/sep.separate(str(src))[0]
        subprocess.run(['ffmpeg','-nostdin','-v','error','-y','-i',str(stem),'-ar','16000',str(output)],check=True)
        z,s=sf.read(output,always_2d=True)
        assert s==16000 and abs(len(z)-n)<=2 and np.isfinite(z).all() and z.std()>1e-4,(len(z),n)
        # Resampling through 44.1 kHz sometimes leaves a single extra sample.
        if len(z)!=n:
            sf.write(output,np.pad(z[:n],((0,max(n-len(z),0)),(0,0))),16000,subtype='PCM_16')
        save(info,dict(clip=k,arm=a,input=sha(p),voice=sha(output),samples=n,resampled=len(z)))
        log('separated',clip=k,arm=a,samples=n,untrimmed=len(z))

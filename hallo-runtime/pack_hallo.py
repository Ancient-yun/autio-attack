"""Stage only the model source, VAE, inference inputs, and the ARM64 media encoder."""
from pathlib import Path
import tarfile,sys,io,json,hashlib,shutil
g,repo,out=map(Path,sys.argv[1:])
src=repo/'hallo'
weights=repo/'pretrained_models'
pkg=out/'code'
def add_code(t, path):
    text=path.read_text(encoding='utf-8')
    if path.name=='motion_module.py':
        # xFormers is imported only in its optional processor path, not used in this job.
        text=text.replace('import xformers\nimport xformers.ops\n','')
        text=text.replace('                _ = xformers.ops.memory_efficient_attention(', '                import xformers.ops\n                _ = xformers.ops.memory_efficient_attention(')
    if path.name=='face_animate.py':
        text=text.replace('for frame_idx in tqdm(range(latents.shape[0])):', 'for frame_idx in range(latents.shape[0]):')
    compile(text,str(path),'exec')
    data=text.encode()
    m=tarfile.TarInfo('code/'+path.relative_to(repo).as_posix()); m.size=len(data);m.mode=0o600
    t.addfile(m,io.BytesIO(data))
with tarfile.open(g/'uploadassets.tar','w') as t:
    for f in ['config.json','input.json','face.safetensors','vocals.wav']:
        p=g/'prep'/f
        t.add(p,'input/'+f)
        (out/'input').mkdir(exist_ok=True)
        shutil.copy2(p,out/'input'/f)
    compile((pkg/'gh200_video.py').read_text(), 'gh200_video.py','exec')
    t.add(pkg/'gh200_video.py','code/gh200_video.py')
    add_code(t,src/'__init__.py')
    for d in ['models','animate']:
        for f in sorted((src/d).glob('*.py')):
            if d=='models' or f.name in ('__init__.py','face_animate.py'):add_code(t,f)
    t.add(weights/'stable-diffusion-v1-5/unet/config.json','models/unet.json')
    for f in ['config.json','diffusion_pytorch_model.safetensors']:
        t.add(weights/'sd-vae-ft-mse'/f,'models/vae/'+f)
    t.add(g/'encoder/imageio_ffmpeg/binaries/ffmpeg-linux-aarch64-v7.0.2','bin/ffmpeg')
print(hashlib.sha256((g/'uploadassets.tar').read_bytes()).hexdigest())

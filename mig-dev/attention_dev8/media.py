"""Prepare a browser player and ordinary H.264 comparisons from archived video frames."""
from core import *
import subprocess, base64, shutil
import imageio_ffmpeg
sys.path.insert(0,str(TOOLS))
import videos as legacy
ff=imageio_ffmpeg.get_ffmpeg_exe()
legacy.CLIPS.update(N)
legacy.D=OUT/'media'
# R & decode paths are always from this run, never a dynamic web server.
legacy.R=R
def encode(b):
    return base64.b64encode(b).decode('ascii')
def webp(im,w,q):
    im=cv2.resize(im,(w,w),interpolation=cv2.INTER_AREA)
    ok,x=cv2.imencode('.webp',im,[cv2.IMWRITE_WEBP_QUALITY,q])
    assert ok
    return x
def strip(imgs,w,q):
    small=np.hstack([cv2.resize(f,(w,w),interpolation=cv2.INTER_AREA) for f in imgs])
    ok,buf=cv2.imencode('.webp',small,[cv2.IMWRITE_WEBP_QUALITY,q])
    assert ok
    return encode(buf)
def sound(k,a):
    src=R/'out'/k/('clean.wav' if a=='C' else a+'/050.wav')
    y,sr=sf.read(src)
    assert sr==16000
    stream=io.BytesIO()
    sf.write(stream,np.pad(y,(0,N[k]*640-len(y))),sr,format='WAV',subtype='PCM_16')
    return encode(stream.getvalue())
def prepare(k):
    # Independent of the attention extraction. WebP reproduces each full 512x512 field of view.
    main=[]; extra=[]
    for imgs in zip(*(decode(k,a) for a in ALL),strict=True):
        main.append(strip(imgs[:3],368,80))
        extra.append(strip(imgs[3:],288,72))
    assert len(main)==len(extra)==N[k]
    item={'base':main,'abl':extra,'wav':{a:sound(k,a) for a in MAIN}}
    out=OUT/'build'/(k+'-raw.json')
    out.write_text(json.dumps(item,separators=(',',':')),encoding='ascii')
    print(k,'webp_pcm_bytes',out.stat().st_size,flush=True)
def atlas(x,lo,hi):
    # Lossless PNG holds three independently scaled 8-bit channels, eight frames per row.
    n,h,w,ch=x.shape
    assert h==w==64 and ch==3
    eight=np.rint(np.clip((x-lo)/(hi-lo),0,1)*255).astype('uint8')
    buf=np.zeros((math.ceil(n/8)*8,h,w,ch),np.uint8)
    buf[:n]=eight
    buf=buf.reshape(-1,8,h,w,ch).transpose(0,2,1,3,4).reshape(-1,512,3)
    ok,b=cv2.imencode('.png',buf[:,:,::-1],[cv2.IMWRITE_PNG_COMPRESSION,5])
    assert ok and np.array_equal(cv2.imdecode(b,1)[:,:,::-1],buf)
    return dict(img=encode(b),lo=lo,hi=hi,clipped=float(((x<lo)|(x>hi)).mean()))
def pack(k,x):
    raw=load(OUT/'build'/(k+'-raw.json'))
    data={}
    for name,lo,hi in [('visual',.82,1.32),('full',.059,.084),('face',.061,.103),('lip',.062,.154)]:
        data[name]=atlas(np.stack([x[a+'_'+name] for a in MAIN],-1),lo,hi)
    data['delta']=atlas(np.stack([x[b+'_visual']-x[a+'_visual'] for a,b in PAIRS],-1),-.115,.115)
    for name in PATHS:
        data['js_'+name]=atlas(np.stack([x[v+'_'+name] for v in PAIRS],-1),0,.045)
    rgb=rgbdata(k)
    for nm,st in [('rgb',0),('rgb2',3)]:
        data[nm]=atlas(rgb[:,st:st+3].transpose(0,2,3,1),0,.15)
    m=masks(x)
    mask=np.uint8(m['mouth'])*255+np.uint8(m['face'])*128
    contours=cv2.morphologyEx(mask,cv2.MORPH_GRADIENT,np.ones((2,2),np.uint8))
    raw['border']=encode(np.packbits(contours>0).tobytes())
    raw['atlas']=data
    pack=OUT/'media'/(k+'.js')
    pack.write_text('window.frameStore["'+k+'"]='+json.dumps(raw,separators=(',',':'))+';',encoding='ascii')
    save(OUT/'data'/(k+'-scales.json'),{z:{n:q for n,q in v.items() if n!='img'} for z,v in data.items()})
    print(k,'offline packet',pack.stat().st_size,flush=True)
def validate(p,n):
    cap=cv2.VideoCapture(str(p))
    assert cap.isOpened() and cap.get(5)==25 and int(cap.get(7))==n
    assert all(cap.grab() for _ in range(n)) and not cap.grab()
    cap.release()
    subprocess.run([ff,'-nostdin','-hide_banner','-v','error','-xerror','-i',str(p),'-map','0:v:0','-map','0:a:0','-f','null','-'],check=True)
def movies(k,x):
    dest=OUT/'media'
    manifest=dest/(k+'-videos.json')
    if manifest.exists():
        meta=load(manifest)
        if len(meta)==3 and all((dest/v['file']).exists() and v['sha256']==sha(dest/v['file']) for v in meta):
            return
    if folder(k)==OLD:
        meta=load(OLD/manifest.name)
        for item in meta:
            assert sha(OLD/item['file'])==item['sha256']
            for fn in [item['file'],item['file'].replace('.mp4','.jpg')]:
                shutil.copyfile(OLD/fn,dest/fn)
            validate(dest/item['file'],N[k])
    else:
        v={a:list(decode(k,a)) for a in MAIN}
        meta=[]
        for mode in ('visual','delta','audio'):
            meta.append(legacy.encode(k,mode,v,x))
            print(k,mode,N[k],flush=True)
    save(manifest,meta)
def reel():
    # Build a contiguous 25 fps stream with one unbroken, padding-correct clean audio track.
    dest=OUT/'media'
    fname=dest/'DEV8-visual.mp4'
    meta=[]
    with (OUT/'build'/'join.txt').open('w',encoding='utf8') as f:
        for k in CLIPS:
            title=k+'-visual.mp4'
            assert sha(dest/title)==load(dest/(k+'-videos.json'))[0]['sha256']
            f.write("file '../media/"+title+"'\nduration "+str(N[k]/25)+"\n")
            v,s=sf.read(R/'out'/k/'clean.wav')
            assert s==16000
            meta.append(np.pad(v,(0,N[k]*640-len(v))))
    wav=OUT/'build'/'clean.wav'
    sf.write(wav,np.concatenate(meta),16000)
    subprocess.run([ff,'-nostdin','-y','-v','error','-xerror','-f','concat','-safe','0','-i',str(OUT/'build'/'join.txt'),
        '-i',str(wav),'-map','0:v:0','-map','1:a','-vf','setpts=N/(25*TB)','-r','25','-c:v','libx264','-pix_fmt','yuv420p',
        '-preset','fast','-threads','5','-crf','18','-c:a','aac','-ar','48000','-b:a','128k','-movflags','+faststart',str(fname)],check=True)
    validate(fname,sum(N.values()))
    print('REEL',sum(N.values()),sha(fname))
def process(k):
    x=maps(k)
    stats,rows=describe(k,x)
    print('Audited',k,stats['qa']['checks'],flush=True)
    pack(k,x)
    movies(k,x)
if __name__=='__main__':
    for command in sys.argv[1:]:
        if command=='prepare':
            for k in CLIPS:
                if not (OUT/'build'/(k+'-raw.json')).exists():prepare(k)
        elif command=='reel':reel()
        elif command in CLIPS:process(command)
        elif command=='available':
            for k in CLIPS:
                if (folder(k)/(k+'.json')).exists() and not (OUT/'media'/(k+'-videos.json')).exists():process(k)
        else:raise ValueError(command)

"""Audit all frames, numeric overlays, manifests and the exported analysis files."""
from core import *
import base64, re, zipfile, platform, shutil
import scipy, imageio_ffmpeg, soundfile
from media import validate
from html.parser import HTMLParser
def unpack(k):
    code=read(OUT/'media'/(k+'.js'))
    assert code.startswith('window.frameStore["'+k+'"]=') and code.endswith(';')
    return json.loads(code[code.index('=')+1:-1])
def verify_packet(k):
    item=unpack(k)
    n=N[k]
    for a,w in [('base',368),('abl',288)]:
        assert len(item[a])==n
        for s in item[a]:
            z=cv2.imdecode(np.frombuffer(base64.b64decode(s,validate=True),np.uint8),1)
            assert z.shape==(w,3*w,3)
    for a in MAIN:
        wav,sr=sf.read(io.BytesIO(base64.b64decode(item['wav'][a],validate=True)))
        assert sr==16000 and len(wav)==n*640
        ref,_=sf.read(R/'out'/k/('clean.wav' if a=='C' else a+'/050.wav'))
        assert np.max(np.abs(ref-wav[:len(ref)]))<=1/32768+.0000001
    x=maps(k)
    qa=check_trace(k,x)
    rgb=rgbdata(k)
    assert len(item['atlas'])==10
    for name,atlas in item['atlas'].items():
        im=cv2.imdecode(np.frombuffer(base64.b64decode(atlas['img'],validate=True),np.uint8),1)
        assert im.shape==(math.ceil(n/8)*64,512,3)
        v=im[:,:,::-1].reshape(-1,64,8,64,3).transpose(0,2,1,3,4).reshape(-1,64,64,3)[:n]
        if name.startswith('rgb'):
            start=0 if name=='rgb' else 3
            expected=rgb[:,start:start+3].transpose(0,2,3,1)
        elif name=='delta':expected=np.stack([x[b+'_visual']-x[a+'_visual'] for a,b in PAIRS],-1)
        elif name.startswith('js_'):expected=np.stack([x[p+'_'+name[3:]] for p in PAIRS],-1)
        else:expected=np.stack([x[a+'_'+name] for a in MAIN],-1)
        q=np.rint(np.clip((expected-atlas['lo'])/(atlas['hi']-atlas['lo']),0,1)*255).astype('uint8')
        assert np.array_equal(q,v),(k,name)
    manifest=load(OUT/'media'/(k+'-videos.json'))
    assert {v['file'] for v in manifest}=={k+'-'+z+'.mp4' for z in ('visual','audio','delta')}
    for v in manifest:
        p=OUT/'media'/v['file']
        assert v['frames']==n and v['fps']==25 and v['audio']=='clean.wav' and v['sha256']==sha(p)
        validate(p,n)
    print('OK',k,'frames',n,'sha',qa['npz_sha'][:12],flush=True)
    return qa
def validate_materials():
    class Check(HTMLParser):
        def __init__(self):
            super().__init__()
            self.links=set();self.ids=set();self.hashes=set()
        def handle_starttag(self,name,attrs):
            at=dict(attrs)
            if 'id' in at:
                assert at['id'] not in self.ids
                self.ids.add(at['id'])
            h=at.get('href')
            if h and h.startswith('#'):self.hashes.add(h[1:])
            elif h:self.links.add(h)
    doc=read(OUT/'index.html')
    assert not re.search('__(DB|BODY|PACKETS|JS)__',doc)
    c=Check();c.feed(doc)
    assert not c.hashes-c.ids
    for v in c.links:
        if v!='analysis.zip':assert (OUT/v).is_file(),v
    assert len([x for x in c.links if x.startswith('../out/')])==48
    html=read(OUT/'Flow-Bridge-DEV8.html')
    assert html.count('window.frameStore["')==8
    for k in CLIPS:assert read(OUT/'media'/(k+'.js')) in html
    del html
    summary=read(OUT/'overview.html')
    assert len(re.findall('class="row" aria-pressed',summary))==8
    validate(OUT/'media'/'DEV8-visual.mp4',895)
    for fn,count in [('attention-frames.csv',895),('outcomes.csv',48),('clips.csv',8),('all-video-frames.csv',895),('overlap-check.csv',12)]:
        with (OUT/'data'/fn).open(encoding='utf-8-sig') as f:
            rows=list(csv.DictReader(f))
        assert len(rows)==count
        if count==895:
            assert all([int(v['frame0']) for v in rows if v['clip']==k]==list(range(N[k])) for k in CLIPS)
    assert CLIPS==('0020','0036','0037','0040','0047','0058','0065','0077')
    print('Checked',len(c.links),'links & report data')
def archive():
    dst=OUT/'analysis.zip'
    srcs={}
    for fn in ['README.md','core.py','media.py','collect.py','report.py','inline.py','portable.py','view.html','player.js','test_view.py','verify.py']:
        srcs['source/mig-dev/attention_dev8/'+fn]=HERE/fn
    srcs['README.md']=HERE/'README.md'
    for fn in ['videos.py','metrics.py','capture.py','environment.sh','launch.sh','transport.py']:
        srcs['source/mig-dev/attention_video/'+fn]=TOOLS/fn
    for fn in ['quality_dev.py','sync_dev.py','run_summary.py','RUN.md']:
        srcs['source/mig-dev/'+fn]=HERE.parent/fn
    for fn in ('capture.py','environment.sh','launch.sh'):
        srcs['source/replay6/'+fn]=OUT/'source'/fn
    for root in [OUT,OLD]:
        for fn in ['done.json','capture.log']:srcs['source/'+('replay6/' if root==OUT else 'replay2/')+fn]=root/fn
    for k in CLIPS:
        for ext in ['.npz','.json']:srcs['maps/'+k+ext]=folder(k)/(k+ext)
        srcs['manifest/'+k+'-videos.json']=OUT/'media'/(k+'-videos.json')
    for p in (OUT/'data').iterdir():
        if p.is_file() and p.suffix in ['.csv','.json']:srcs['data/'+p.name]=p
    checks={name:sha(p) for name,p in srcs.items()}
    with zipfile.ZipFile(dst.with_suffix('.part'),mode='w',compression=zipfile.ZIP_DEFLATED,compresslevel=2) as z:
        for name,p in srcs.items():z.write(p,name)
        z.writestr('sha256.json',json.dumps(checks,indent=2))
    with zipfile.ZipFile(dst.with_suffix('.part')) as z:
        for name,digest in json.loads(z.read('sha256.json')).items():assert hashlib.sha256(z.read(name)).hexdigest()==digest,name
    dst.with_suffix('.part').replace(dst)
    for name in ['core.py','media.py','collect.py','report.py','inline.py','portable.py','view.html','player.js','test_view.py','verify.py','README.md']:
        shutil.copyfile(HERE/name,OUT/'source'/name)
    files=[OUT/p for p in ['Flow-Bridge-DEV8.html','report.html','index.html','overview.html','analysis.zip','media/DEV8-visual.mp4']]
    files+=sorted((OUT/'media').glob('*.js'))+sorted((OUT/'media').glob('????-*.mp4'))
    save(OUT/'checksums.json',{p.relative_to(OUT).as_posix():dict(bytes=p.stat().st_size,sha256=sha(p)) for p in files})
    print('Verified archive',len(checks),'entries',dst.stat().st_size)
def main():
    stats={k:verify_packet(k) for k in CLIPS}
    validate_materials()
    summary=dict(run=R.name,clips=list(CLIPS),frames=N,all_outputs=48,all_frames=6*sum(N.values()),attention_videos=24,
            attention_frames=3*sum(N.values()),webp_frame_triples=2*sum(N.values()),averaged_map_arrays=21*8,
            internal_checks=sum(v['checks'] for v in stats.values()),max_relative_l2=max(v['l2'] for v in stats.values()),
            max_mass_error=max(v['mass_error'] for v in stats.values()),visual_reel_frames=sum(N.values()),
            local_versions=dict(python=platform.python_version(),numpy=np.__version__,cv2=cv2.__version__,
                                scipy=scipy.__version__,imageio_ffmpeg=imageio_ffmpeg.__version__,soundfile=soundfile.__version__),
            captured=stats)
    save(OUT/'data'/'validation.json',summary)
    archive()
if __name__=='__main__':
    if len(sys.argv)==1:main()
    else:
        for k in sys.argv[1:]:
            if k in CLIPS:verify_packet(k)
            if k=='archive':archive()

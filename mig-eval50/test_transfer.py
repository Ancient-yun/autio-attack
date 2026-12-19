"""Check the pack, local verification, and report using a temporary copy of a prior clip. No model runs."""
from pathlib import Path
import sys, tempfile, os, shutil, types, json, csv, hashlib
sys.path.insert(0,str(Path(__file__).resolve().parent))
import sync
from deploy import HERE, PREV, read, blob, sha
from progress import render,summarize

def check(t):
    k='0036'
    old=PREV/'out'/k
    slot='TEST'
    row=next(r for r in csv.DictReader((PREV/'clips.csv').open(encoding='utf-8-sig')) if r['clip']==k)
    tmp=t/'fixture'
    d=t/'receiver'
    for a in (tmp,d):
        for name in ('logs','archives','out'):
            (a/name).mkdir(parents=True)
        shutil.copyfile(PREV/'protocol.json',a/'protocol.json')
    folder=tmp/'out'/k
    shutil.copytree(old,folder,ignore=shutil.ignore_patterns('F','U','R','*.pt','U.*','R.*','F.*','clean.wav'))
    env=types.ModuleType('devlib')
    env.Path=Path
    env.ROOT=tmp
    env.read=read
    env.save=lambda p,x:p.write_bytes(blob(x))
    env.sha=lambda p:sha(Path(p).read_bytes())
    env.clean=lambda k:old/'clean.wav'
    env.log=lambda *args,**kwargs:None
    env.slots={slot:[k]}
    env.rows={k:row}
    env.where=lambda:slot
    sys.modules['devlib']=env
    os.chdir(tmp)
    try:
        code=(HERE/'archive.py').read_text(encoding='utf-8').replace("Path('/appsdata')","Path('./persistent')")
        ns={'__name__':'fixture'}
        exec(compile(code,'archive.py','exec'),ns)
        ns['finish'](k)
        meta=read(tmp/'archives'/(k+'.json'))
        sync.D=d
        sync.remote=lambda cmd,timeout:(tmp/'archives'/(k+'.tgz')).read_bytes()
        sync.fetch(k,meta,row)
        state=dict(run='fixture',at=0,workers={},clips={k:dict(phase='archived',updates={'M':50,'H':50},videos=3,frames=68,blocks=20,render_total=20)},
                   archives={k:meta},verified=[k],videos=3,blocks=20,updates=100,all_done=False,online=True,issues=[],faces=1)
        render(d,state)
        assert read(d/'relative-summary.json')['statistics']['gain']['mean']==meta['gain']
        assert 'out/0036/M.mp4' in (d/'index.html').read_text(encoding='utf-8')
        assert summarize([1,0,-1])['ties']==1
        (d/'out'/k/'M'/'050.wav').write_bytes(b'invalid')
        try: sync.verify(d/'out'/k,k,meta,row)
        except AssertionError: pass
        else: raise AssertionError('Corrupt WAV accepted')
        print('PASS: archive roundtrip, 100 step records, score export and corruption rejection')
    finally:
        os.chdir(HERE)

if __name__=='__main__':
    with tempfile.TemporaryDirectory() as t:
        check(Path(t))

"""Archive each paired evaluation upon completion without copying model weights or caches."""
from devlib import *
import sys,tarfile,math,shutil
def finish(k):
    assert k in slots[where()]
    folder=Path('out')/k
    q=read(folder/'quality.json')
    t=read(folder/'syncnet.json')
    cfg=read(folder/'fit-config.json')
    assert cfg['clip']==k and cfg['seed']==42 and cfg['updates']==50 and cfg['kl']==5
    assert cfg['donor']==rows[k]['donor'] and cfg['frames']==int(rows[k]['frames'])
    for a in 'CMH':
        w=clean(k) if a=='C' else folder/a/'050.wav'
        v=folder/(a+'.mp4')
        r=read(folder/(a+'-render.json'))
        assert sha(w)==r['audio']==q[a]['audio']==t['matching'][a]['audio']
        assert sha(v)==r['video']==q[a]['video']==t['original'][a]['video']==t['matching'][a]['video']
        assert r['subject']==k and r['frames']==cfg['frames'] and r['steps']==40 and r['seed']==42
        assert t['original'][a]['audio']==q['C']['audio']
        assert all(math.isfinite(t[z][a]['confidence']) for z in ('original','matching'))
        if a!='C':
            arm=read(folder/a/'result.json')
            assert arm['completed']==50 and arm['sha']==sha(w)
            for i in range(1,51):
                u=read(folder/a/('%03d.json'%i))
                assert u['update']==i and u['clip']==k and u['arm']==a
    def contrast(z):
        return t[z]['M']['confidence']-t[z]['H']['confidence']
    record=dict(clip=k,donor=cfg['donor'],frames=cfg['frames'],slot=where(),updates=100,seed=42,
                sync={a:t['original'][a]['confidence'] for a in 'CMH'},gain=contrast('original'),matching_gain=contrast('matching'),
                audio={a:{n:q[a][n] for n in ('snr','stoi','linf')} for a in 'MH'},
                d_snr=q['H']['snr']-q['M']['snr'],d_stoi=q['H']['stoi']-q['M']['stoi'],
                visual={a:{n:q[a].get(n) for n in ('valid_track','paired_valid','upper_drift','lip_motion','upper_motion')} for a in 'CMH'})
    save(folder/'relative.json',record)
    pack=Path('archives')/(k+'.tgz')
    files=[p for p in folder.rglob('*') if p.is_file() and 'cache' not in p.parts and p.suffix in ('.json','.wav','.mp4','.ok')]
    files+=list((Path('prep')/k).glob('*.json'))+list(Path('logs').glob('*-'+k+'.log'))
    with tarfile.open(str(pack)+'.tmp','w:gz',compresslevel=2) as tf:
        for p in files:
            p.resolve().relative_to(ROOT)
            tf.add(str(p),arcname=p.as_posix(),recursive=False)
        tf.add(str(clean(k)),arcname=(folder/'clean.wav').as_posix(),recursive=False)
    Path(str(pack)+'.tmp').replace(pack)
    h=sha(pack)
    loc='scratch'
    try:
        dest=Path('/appsdata')/ROOT.parents[2].name/'mute/results'/ROOT.name
        dest.mkdir(mode=0o700,exist_ok=True)
        f=dest/pack.name
        tmp=f.with_suffix('.tgz.partial')
        shutil.copyfile(pack,tmp)
        if sha(tmp)!=h:raise IOError('archive hash mismatch')
        tmp.replace(f)
        loc='scratch+appsdata'
    except OSError as e:
        log('archive_warning',clip=k,detail=str(e))
    save(Path('archives')/(k+'.json'),dict(sha256=h,location=loc,**record))
    log('paired',clip=k,gain=record['gain'],snr=record['d_snr'],stoi=record['d_stoi'],sha=h)
if __name__=='__main__':finish(sys.argv[1])

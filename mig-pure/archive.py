"""Validate a fresh bridge arm and pair it with immutable controls."""
import sys
import math
import shutil
import tarfile
from pathlib import Path
from devlib import ROOT, SPEC, slots, where, clean, sha, log, read, save
from verify import validate


def finish(k):
    assert k in slots[where()]
    folder = Path('out')/k
    ref = read('references.json')[k]
    record = validate(folder,k,ref,SPEC,sha('protocol.json'))
    assert sha(clean(k)) == ref['clean'] and sha(folder/'C.mp4') == ref['clean_video']
    save(folder/'relative.json',record)
    pack = Path('archives')/(k+'.tgz')
    files = [p for p in folder.rglob('*') if p.is_file() and 'cache' not in p.parts
             and p.suffix in ('.json','.wav','.mp4','.ok') and p.name != 'C.mp4']
    files += list(Path('logs').glob('*-'+k+'.log'))
    with tarfile.open(str(pack)+'.tmp','w:gz',compresslevel=2) as tf:
        for p in files:
            p.resolve().relative_to(ROOT)
            tf.add(str(p),arcname=p.as_posix(),recursive=False)
    Path(str(pack)+'.tmp').replace(pack)
    h = sha(pack)
    loc = 'scratch'
    try:
        dest = Path('/appsdata')/ROOT.parents[2].name/'mute/results'/ROOT.name
        dest.mkdir(mode=0o700,exist_ok=True)
        f = dest/pack.name
        tmp = f.with_suffix('.tgz.partial')
        shutil.copyfile(pack,tmp)
        if sha(tmp) != h:
            raise IOError('archive hash mismatch')
        tmp.replace(f)
        loc = 'scratch+appsdata'
    except OSError as e:
        log('archive_warning',clip=k,detail=str(e))
    save(Path('archives')/(k+'.json'),dict(sha256=h,location=loc,**record))
    log('paired',clip=k,gain=record['M_minus_'+SPEC['arms'][0]],sha=h)


if __name__ == '__main__':
    finish(sys.argv[1])

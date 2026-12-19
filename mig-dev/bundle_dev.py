"""Build the exact DEV8 inputs and source files without running any model locally."""
import tarfile,hashlib,io,sys,json,ast,csv
from pathlib import Path
repo=Path(__file__).resolve().parent
plan=repo.parent/'flow-bridge-plan'
source=Path.home()/'mute-local'
info=json.loads((plan/'protocol.json').read_text())
sys.path.insert(0,str(repo.parent))
from experiment_paths import RESULTS as data
def sha(b):return hashlib.sha256(b).hexdigest()
def add(name,b):
    obj=tarfile.TarInfo(name)
    obj.size=len(b)
    obj.mode=0o700 if name.endswith('.sh') else 0o600
    tar.addfile(obj,io.BytesIO(b))
    hashes[name]=sha(b)
def get_functions(src):
    tree=ast.parse(src)
    return '\n\n'.join(ast.get_source_segment(src,n) for n in tree.body if (isinstance(n,ast.Assign) and getattr(n.targets[0],'id',None) in ('lip_ids','silhouette_ids')) or isinstance(n,ast.FunctionDef) and n.name in {
        "compute_face_landmarks","get_landmark","get_landmark_overframes","get_lip_mask","get_face_mask",
        "get_union_lip_mask","get_union_face_mask","get_mask","expand_region","get_blur_mask","blur_mask",
        "get_background_mask","get_sep_face_mask"})
mode=sys.argv[1]
dest=Path(sys.argv[2])
hashes={}
with tarfile.open(dest,'w:gz') as tar:
    if mode=='input':
        for row in csv.DictReader((plan/'clips.csv').open(encoding='utf-8-sig')):
            if row['stage']!='development':continue
            b=(data/row['eval_png']).read_bytes()
            assert sha(b)==row['eval_png_sha256']
            add('portraits/'+row['clip']+'.png',b)
        hallo=source/'hallo'/'hallo'
        utils=get_functions((hallo/'utils/util.py').read_text(encoding='utf-8'))
        prefix='from __future__ import annotations\nimport os, cv2, numpy as np, mediapipe as mp\nfrom PIL import Image\n'
        add('face_util.py',(prefix+utils).encode())
        img=(hallo/'datasets/image_processor.py').read_text(encoding='utf-8')
        add('face_processor.py',img.replace('from ..utils.util import','from face_util import').encode())
        sync=source/'MUTE'/'eval/syncnet'
        for f in sync.rglob('*.py'):
            add('syncnet/'+f.relative_to(sync).as_posix(),f.read_bytes())
        assert hashes['syncnet/evaluate_syncnet.py']==info['source_sha256']['MUTE/eval/syncnet/evaluate_syncnet.py']
        add('tasks.csv',(plan/'tasks.csv').read_bytes())
        for name in ['prepare_dev.py','prepare_dev.sh','separate_dev.py','devlib.py','fb8setup.sh']:
            add(name,(repo/name).read_bytes().replace(b'\r\n',b'\n'))
    else:
        if mode=='fit':
            # Keep the verified MUTE and per-layer checkpoint operations identical to the probe.
            src=(repo.parent/'mig-probe/pilot.py').read_text(encoding='utf8')
            core=src[:src.index('    def __init__(self, clip, out):')]+src[src.index('    def prepare_mute(self):'):src.index('    def term(self,delta,k):')]
            assert core.count('seq_len=16')==1 and core.count('if k<2:')==2
            core=core.replace('seq_len=16','seq_len=self.frames').replace('if k<2:', 'if k<5:')
            core=core.replace('        self.fixed=mute.', '        torch.manual_seed(SEED)\n        random.seed(SEED)\n        self.fixed=mute.')
            core=core.replace('        self.target,self.N=mute.', '        torch.manual_seed(SEED)\n        random.seed(SEED)\n        self.target,self.N=mute.')
            compile(core,'dev_core.py','exec')
            add('dev_core.py',core.encode())
        for name in sys.argv[3:]:
            text=(repo/name).read_bytes().replace(b'\r\n',b'\n')
            if name.endswith('.py'):compile(text,name,'exec')
            add(name,text)
    add(mode+'_hashes.json',json.dumps(hashes,indent=2).encode())
print(dest.name,len(hashes),dest.stat().st_size,sha(dest.read_bytes()))

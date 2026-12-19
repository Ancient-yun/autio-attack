"""Build P from the exact paired evaluation sources. Use the active SSH for staging only."""
from pathlib import Path
import csv, hashlib, io, json, shlex, sys, tarfile

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from experiment_paths import FLOW as ROOT, RUNS
PRIOR=ROOT/'fb-eval50-pgd50-20261218-0531'
RUN='fb-pure-early50-20261219-0123'
D=ROOT/RUN
REMOTE=RUNS+'/'+RUN
sys.path.insert(0,str(HERE))
from verify import read,sha

def blob(x):
    return json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False).encode()

def digest(data):
    return hashlib.sha256(data).hexdigest()

def execute(cmd,data=b'',timeout=175):
    sys.path.insert(0,str(HERE.parent/'mig-dev'/'attention_video'))
    from transport import exec_existing
    return exec_existing(cmd,data,timeout=timeout)

def remote(cmd,data=b'',timeout=175):
    return execute('cd '+shlex.quote(REMOTE)+'; '+cmd,data,timeout)

def references(spec):
    directory=ROOT/'results-20261219'
    old=read(directory/'verified.json')
    assert old['run']==PRIOR.name and sorted(old['clips'])==spec['ids']
    refs={}
    for k,meta in old['clips'].items():
        path=(directory/meta['folder']).resolve()
        path.relative_to(ROOT.resolve())
        assert path.name==k
        cfg=read(path/'fit-config.json')
        assert cfg['version']['protocol.json']==sha(PRIOR/'protocol.json')
        q=read(path/'quality.json')
        t=read(path/'syncnet.json')
        assert cfg['clip']==k and cfg['seed']==42 and cfg['updates']==50
        for arm in 'CMH':
            audio=sha(path/'clean.wav' if arm=='C' else path/arm/'050.wav')
            assert audio==q[arm]['audio']==t['matching'][arm]['audio']
            assert sha(path/(arm+'.mp4'))==q[arm]['video']==t['original'][arm]['video']==t['matching'][arm]['video']
            assert t['original'][arm]['audio']==cfg['version']['clean']
        refs[k]=dict(archive=meta['archive'], clean=cfg['version']['clean'], vocal=cfg['version']['vocal'],
            donor=cfg['donor'],donor_sha=cfg['version']['donor'], frames=cfg['frames'],
            initial_sha=cfg['initial_sha'], clean_video=q['C']['video'],
            sync_sha=sha(path/'syncnet.json'),quality_sha=sha(path/'quality.json'),
            sync={a:t['original'][a]['confidence'] for a in 'CMH'},
            matching={a:t['matching'][a]['confidence'] for a in 'CMH'},
            snr={a:q[a]['snr'] for a in 'MH'},stoi={a:q[a]['stoi'] for a in 'MH'})
    for k,ref in refs.items():
        refs[ref['donor']]['face_sha']=ref['donor_sha']
    assert all('face_sha' in r for r in refs.values())
    return refs

def build():
    D.mkdir(exist_ok=True)
    if (D/'deployed.ok').exists():
        raise RuntimeError('Use a fresh directory for a new deployment')
    old=read(PRIOR/'protocol.json')
    assert old['updates']==50 and old['blocks']==404 and old['arms']==['C','M','H']
    spec={key:old[key] for key in ('dataset','ids','slots','models','updates','seed','frames','blocks',
                                   'manifest_sha256','source_sha256','hallo','bridge')}
    spec.update(run=RUN,prior=PRIOR.name,prior_protocol_sha256=sha(PRIOR/'protocol.json'),
                arms=['P'],controls_reused=['C','M','H'],kl_updates=0,embedding_updates=0,loss='flow_bridge_only',
                pgd={k:old['pgd'][k] for k in ('sr','initialization','linf','step','loss_direction',
                     'waveform_format','selection','shared_dynamic_range')},
                comparison=dict(reference='archived MUTE M and MUTE + uniform-step bridge H',alternative='P: pure early bridge',
                    primary='Original WAV SyncNet M minus P and H minus P. Positive favors P.',
                    secondary='Matching WAV SyncNet M minus P and H minus P. SNR and STOI P minus control.',
                    scope='Two changes together: no MUTE losses, early DDIM steps. No quality gates.'))
    spec['pgd'].update(stft_weight=0,phase_kl_weight=0,phase_embed_weight=0)
    spec['bridge'].update(weight=1,ddim_indices_zero_based=[1,3,5,7],
             independent_score='Probe the clean signal and final P on the same early donor states, one per block.')
    bundle={'references.json':blob(references(spec)),'protocol.json':blob(spec),'clips.csv':(PRIOR/'clips.csv').read_bytes()}
    assert digest(bundle['clips.csv'])==spec['manifest_sha256']['clips.csv']
    verified={}
    for g in ('input','fit','measure','render'):
        verified.update(read(PRIOR/(g+'_hashes.json')))
    def src(name):
        raw=(PRIOR/name).read_bytes()
        assert digest(raw)==verified[name]
        return raw.decode()
    def patch(name,*changes):
        code=src(name)
        for a,b in changes:
            assert code.count(a)==1,(name,a)
            code=code.replace(a,b)
        bundle[name]=code.encode()
    patch('devlib.py',('jupyter-mute-fb-','jupyter-fb-early-'),("['C','M','H']","['P']"))
    bundle['devlib.py']+=b"\nassert SPEC['loss']=='flow_bridge_only'\nfor f,h in read('source_hashes.json').items():assert sha(f)==h,f\n"
    core=src('dev_core.py')
    helpers=core[core.index('def grad_norm'):core.index('class Pilot:')]
    bundle['bridge_runtime.py']=('from contextlib import contextmanager\nimport torch\nfrom torch.utils.checkpoint import checkpoint\n'+helpers).encode()
    patch('render_dev.py',('INDICES=(8,16,24,32)','INDICES=(1,3,5,7)'),
          ('if i==8:', 'if i==INDICES[0]:'),("['donor','C','M','H']","['donor','P']"),
          ("d['states']=states","assert [count[i] for i in INDICES]==[974,924,874,824], count\n            d['states']=states"))
    patch('separate_dev.py',('set("CMH")','set("P")'))
    patch('quality_dev.py',('for a in "CMH":','for a in "CP":'))
    patch('sync_dev.py',("for a in 'CMH':","for a in 'P':"),("len(result['matching'])==3","len(result['matching'])==1"))
    patch('sync_dev.sh')
    for f in ['worker.sh','setup.sh','fit_pure.py','archive.py','verify.py']:
        bundle[f]=(HERE/f).read_bytes().replace(b'\r\n',b'\n')
    for name in ('fit_pure.py','bridge_runtime.py'):
        for forbidden in (b'mute_core',b'prepare_mute',b'base_gradient',b'spectral(',b'import mute'):
            assert forbidden not in bundle[name]
    bundle['source_hashes.json']=blob({n:digest(x) for n,x in bundle.items()})
    with tarfile.open(D/'source.tgz','w:gz') as tar:
        for name,data in bundle.items():
            if name.endswith('.py'):
                compile(data,name,'exec')
            (D/name).write_bytes(data)
            m=tarfile.TarInfo(name)
            m.size=len(data)
            m.mode=0o700 if name.endswith('.sh') else 0o600
            tar.addfile(m,io.BytesIO(data))
    print(RUN,'verified 50 controls, 404 blocks x 2, PGD 2500, bytes',(D/'source.tgz').stat().st_size)

def send():
    assert not (D/'deployed.ok').exists()
    trial=(D/'source.tgz').read_bytes()
    execute('mkdir -m 700 '+REMOTE)
    assert remote('cat > source.tgz && sha256sum source.tgz',trial).decode().split()[0]==digest(trial)
    print(remote('tar -xzf source.tgz; bash setup.sh').decode())
    (D/'deployed.ok').write_text(digest(trial))

if __name__=='__main__':
    for mode in sys.argv[1:]:
        {'build':build,'send':send}[mode]()

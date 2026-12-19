"""Create the 50-clip matched experiment from the archived, tested DEV implementation."""
from pathlib import Path
import io,hashlib,json,sys,csv,tarfile,shlex,subprocess
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from experiment_paths import RESULTS as ROOT, RUNS
PREV=ROOT/'flow-bridge-v1'/'fb-dev8-20261218-0005'
RUN='fb-eval50-pgd50-20261218-0531'
D=PREV.parent/RUN
REMOTE=RUNS+'/'+RUN
def sha(b):return hashlib.sha256(b).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def blob(obj):return json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False).encode('utf-8')
def exec_remote(s,data=b'',timeout=170):
    sys.path.insert(0,str(HERE.parent/'mig-dev'/'attention_video'))
    import transport
    return transport.exec_existing(s,data,timeout)
def remote(s,data=b'',timeout=170):
    return exec_remote('cd '+shlex.quote(REMOTE)+'; '+s,data,timeout)
def build():
    proto=read(PREV/'protocol.json')
    pairs=read(ROOT/'raw/th1kh/pairs.json')['pairs']
    data=list(csv.DictReader((PREV/'clips.csv').open(encoding='utf-8-sig')))
    ev={r['clip']:r for r in data if r['stage']=='evaluation'}
    assert len(ev)==50 and set(ev)==set(pairs)=={p.stem for p in (ROOT/'raw/portraits').glob('*.jpg')}
    assert not set(ev).intersection(read(PREV/'health.json')['verified'])
    assert sorted(ev)==sorted(proto['stages']['evaluation']['ids'])
    assert len({r['experiment_wav_sha256'] for r in ev.values()})==50
    slots={s:[] for s in ('0063','0072','0031','0032')}
    cost=lambda k:int(ev[k]['blocks16'])
    for k in sorted(ev,key=lambda k:(-cost(k),k)):
        slot=min(slots,key=lambda s:(sum(4*cost(t)+6 for t in slots[s]),len(slots[s]),s))
        slots[slot].append(k)
    for slot,ids in slots.items():
        ids.sort(key=lambda k:(cost(k),k))
        print(slot,len(ids),sum(cost(k) for k in ids),'first',ids[0])
    assert sum(map(cost,ev))==404
    D.mkdir(exist_ok=True)
    if (D/'deployed.ok').exists():raise RuntimeError('Run already deployed')
    base={}
    for group in ['input','fit','measure','render']:
        with tarfile.open(PREV/'code'/('fb8-'+group+'.tgz')) as tf:
            check=json.load(tf.extractfile(group+'_hashes.json'))
            for key,h in check.items():
                b=tf.extractfile(key).read()
                assert sha(b)==h
                base[key]=b
    def edited(name,*pairs):
        s=base[name].decode('utf-8')
        for original,replacement in pairs:
            assert s.count(original)==1,(name,original)
            s=s.replace(original,replacement)
        return s.encode()
    def local(name):return (HERE/name).read_bytes().replace(b'\r\n',b'\n')
    files={}
    def group(name,entries):
        assert set(entries).isdisjoint(files)
        files.update(entries)
        files[name+'_hashes.json']=blob({a:sha(b) for a,b in entries.items()})
    inp={k:b for k,b in base.items() if k.startswith('syncnet/') or k in ['face_processor.py','face_util.py','prepare_dev.sh']}
    inp['devlib.py']=local('devlib.py')
    inp['setup.sh']=local('setup.sh')
    inp['prepare_dev.py']=edited('prepare_dev.py',('        image=Path','        if (folder/"face.json").is_file() and (folder/"face.safetensors").is_file() and sha(folder/"face.safetensors")==read(folder/"face.json")["sha"]:continue\n        image=Path'))
    inp['separate_dev.py']=edited('separate_dev.py',('set("CMHRUF")','set("CMH")'))
    buf=io.StringIO(newline='')
    wr=csv.DictWriter(buf,fieldnames=list(data[0]));wr.writeheader()
    for k,row in ev.items():
        assert row['donor']==pairs[k]!=k and row['source_samples']==row['samples'] and int(row['start_sample'])==0
        assert sha((ROOT/row['source_wav']).read_bytes())==row['experiment_wav_sha256']==row['source_wav_sha256']
        b=(ROOT/row['eval_png']).read_bytes()
        assert sha(b)==row['eval_png_sha256']==ev[next(a for a in pairs if pairs[a]==k)]['donor_png_sha256']
        inp['portraits/'+k+'.png']=b
        wr.writerow(row)
    inp['clips.csv']=buf.getvalue().encode('utf-8-sig')
    spec=dict(run=RUN,dataset='TalkingHead-1KH / Silencer portrait IDs',ids=sorted(ev),slots=slots,
        models=['Hallo'],arms=['C','M','H'],updates=50,kl_updates=5,embedding_updates=45,
        seed=42,frames=sum(int(r['frames']) for r in ev.values()),blocks=404,
        manifest_sha256={'clips.csv':sha(inp['clips.csv'])},source_sha256=proto['source_sha256'],
        pgd=proto['pgd'],hallo=proto['hallo'],bridge=proto['bridge'],
        comparison=dict(reference='MUTE 50',alternative='MUTE + harmonic bridge 50',pair_by='clip',
        primary='original WAV SyncNet M minus H',secondary='matching WAV SyncNet M minus H',
        audio='SNR H minus M in dB, STOI H minus M. No thresholds or exclusions.',
        missing='Report missing pairs separately. Never discard measured values on quality grounds.',
        aggregation='Equal-weight paired differences, wins, ties, losses, paired bootstrap 95% CI at clip level.'),
        source_dev_run=PREV.name)
    spec['bridge']['weight']=spec['bridge']['weight'].replace(' R and U calibrate separately.', '')
    spec['bridge']['independent_score']='fixed donor probe bank before and after PGD. The original audio conditions the model. The paired evaluation portrait is reserved for final renders.'
    inp['protocol.json']=blob(spec)
    group('input',inp)
    group('fit',{'dev_core.py':base['dev_core.py'],'fit_dev.py':edited('fit_dev.py',
        ("for a in ('H','M','R','U','F'):","for a in ('H','M'):"),('updates=250','updates=100'),('M/H/R/U/F','M/H'))})
    group('render',{'render_dev.py':edited('render_dev.py',("['donor','C','M','H','R','U','F']","['donor','C','M','H']"),('Hallo DEV8','Hallo EVAL50')),
           'worker.sh':local('worker.sh'),'archive.py':local('archive.py')})
    group('measure',{'sync_dev.py':edited('sync_dev.py',("'CMHRUF'","'CMH'"),("len(result['matching'])==6","len(result['matching'])==3")),
        'sync_dev.sh':base['sync_dev.sh'],
        'quality_dev.py':edited('quality_dev.py',('"CMHRUF"','"CMH"'),('DEV video','EVAL video'),
        (',visual_pass=False',''),('''    rec['visual_pass']=valid>=.95 and rec['upper_drift']<=.035 and (rec['upper_reference_motion']<.0005 or rec['upper_motion']>=.25*rec['upper_reference_motion'])''',''),
        ("audio_pass=a=='C' or snr>=30 and score>=.95,video=sha(v)","video=sha(v)"))})
    assert files['dev_core.py'].count(b'if k<5:')==2
    assert b'for i in range(start,50):' in files['fit_dev.py']
    for name,b in files.items():
        if name.endswith('.py'):compile(b,name,'exec')
        if '/' not in name:(D/name).write_bytes(b)
    with tarfile.open(D/'source.tgz','w:gz',compresslevel=1) as z:
        for name,b in files.items():
            header=tarfile.TarInfo(name);header.size=len(b);header.mode=0o700 if name.endswith('.sh') else 0o600
            z.addfile(header,io.BytesIO(b))
    print('Bundle bytes',(D/'source.tgz').stat().st_size)
def send():
    trial=(D/'source.tgz').read_bytes()
    tag=sha(trial)
    exec_remote('mkdir -m 700 '+REMOTE)
    assert remote('cat > source.tgz && sha256sum source.tgz',trial).decode().split()[0]==tag
    print(remote('tar -xzf source.tgz; bash setup.sh').decode())
    (D/'deployed.ok').write_text(tag)
if __name__=='__main__':
    for mode in sys.argv[1:]:
        {'build':build,'send':send}[mode]()

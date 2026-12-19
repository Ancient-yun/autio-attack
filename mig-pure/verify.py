import json
import hashlib
import math
from pathlib import Path

def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def validate(folder,k,ref,spec,protocol_sha):
    cfg = read(folder/'fit-config.json')
    assert cfg['clip']==k and cfg['arm']=='P' and cfg['seed']==42 and cfg['updates']==50
    assert cfg['kl']==cfg['embedding']==cfg['stft']==0 and cfg['loss']=='flow_bridge_only'
    assert cfg['initial_sha']==ref['initial_sha'] and cfg['version']['protocol.json']==protocol_sha
    assert cfg['version']['clean']==ref['clean'] and cfg['version']['vocal']==ref['vocal']
    assert cfg['donor']==ref['donor'] and cfg['frames']==ref['frames']
    assert cfg['version']['donor']==ref['donor_sha']
    assert cfg['alpha']==.0002 and cfg['epsilon']==.004
    indices=spec['bridge']['ddim_indices_zero_based']
    assert indices==[1,3,5,7] and cfg['steps']==40
    n=(cfg['frames']+15)//16
    assert cfg['blocks']==n
    for i in range(50):
        s=read(folder/'P'/f'{i+1:03d}.json')
        assert s['clip']==k and s['arm']=='P' and s['update']==i+1
        assert [s['block'],s['index']]==cfg['schedule'][i]==[i%n,indices[(i//n+i%n)%4]]
        assert s['timestep']==999-25*s['index'] and s['valid_rows']>0
        assert math.isfinite(s['bridge']) and math.isfinite(s['bridge_rms']) and s['bridge_rms']>0
        assert 0<s['linf']<=.004 and not {'base','base_rms','weight'}.intersection(s)
        if i+1 in (1,5,10,25,50):
            assert s['sha']==sha(folder/'P'/f'{i+1:03d}.wav')
    p=read(folder/'P'/'result.json')
    assert p['completed']==50 and p['sha']==s['sha'] and len(p['probe'])==len(p['probe_clean'])==n
    q=read(folder/'quality.json')
    t=read(folder/'syncnet.json')
    v=sha(folder/'P.mp4')
    assert q['C']['audio']==ref['clean'] and q['C']['video']==ref['clean_video']
    assert q['P']['linf']<=.004 and all(math.isfinite(q['P'][m]) for m in ('snr','stoi'))
    r=read(folder/'P-render.json')
    assert r['clip']==r['subject']==k and r['steps']==40 and r['seed']==42 and r['frames']==cfg['frames']
    assert r['voice']==sha(folder/'P'/'vocals.wav')==read(folder/'P'/'separation.json')['voice']
    assert r['video']==q['P']['video']==v and r['audio']==q['P']['audio']==p['sha']
    for label, audio in [('original',ref['clean']),('matching',p['sha'])]:
        e=t[label]['P']
        assert e['audio']==audio and e['video']==v and math.isfinite(e['confidence'])
    result=dict(clip=k,frames=cfg['frames'],donor=cfg['donor'],updates=50,
                sync=dict(ref['sync'],P=t['original']['P']['confidence']),
                matching=dict(ref['matching'],P=t['matching']['P']['confidence']),
                snr=dict(ref['snr'],P=q['P']['snr']),stoi=dict(ref['stoi'],P=q['P']['stoi']),
                linf=q['P']['linf'],anchor=ref['archive'])
    for a in 'MH':
        result[a+'_minus_P']=result['sync'][a]-result['sync']['P']
        result[a+'_minus_P_matching']=result['matching'][a]-result['matching']['P']
        for m in ('snr','stoi'):
            result['P_minus_'+a+'_'+m]=result[m]['P']-result[m][a]
    return result

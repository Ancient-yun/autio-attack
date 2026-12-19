import json
import hashlib
import math
from pathlib import Path

def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def validate(folder,k,ref,spec,protocol_sha):
    assert spec['arms'] in (['P'], ['D'])
    arm = spec['arms'][0]
    cfg = read(folder/'fit-config.json')
    assert cfg['clip']==k and cfg['arm']==arm and cfg['seed']==42 and cfg['updates']==50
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
    if arm=='D':
        donors=spec['donors'][k]
        assert donors==cfg['donors'] and len(set(donors))==len(donors)==spec['donor_count']
        assert k not in donors and donors[0]==ref['donor']
        assert cfg['reduction']==spec['reduction']=='mean_per_donor_before_sign'
        assert cfg['donor_hashes']=={d:spec['face_hashes'][d] for d in donors}
        assert cfg['donor_hashes'][donors[0]]==ref['donor_sha']
    for i in range(50):
        s=read(folder/arm/f'{i+1:03d}.json')
        assert s['clip']==k and s['arm']==arm and s['update']==i+1
        assert [s['block'],s['index']]==cfg['schedule'][i]==[i%n,indices[(i//n+i%n)%4]]
        assert s['timestep']==999-25*s['index'] and s['valid_rows']>0
        assert math.isfinite(s['bridge']) and math.isfinite(s['bridge_rms']) and s['bridge_rms']>0
        assert 0<s['linf']<=.004 and not {'base','base_rms','weight'}.intersection(s)
        if arm=='D':
            losses,counts=s['donor_losses'],s['donor_rows']
            assert set(losses)==set(counts)==set(donors)
            assert all(type(v) is int and v>0 for v in counts.values())
            assert sum(counts.values())==s['valid_rows']
            assert all(math.isfinite(v) for v in losses.values())
            assert math.isclose(math.fsum(losses.values())/len(donors),s['bridge'],abs_tol=1e-10)
        if i+1 in (1,5,10,25,50):
            assert s['sha']==sha(folder/arm/f'{i+1:03d}.wav')
    p=read(folder/arm/'result.json')
    assert p['arm']==arm
    assert p['completed']==50 and p['sha']==s['sha'] and len(p['probe'])==len(p['probe_clean'])==n
    q=read(folder/'quality.json')
    t=read(folder/'syncnet.json')
    v=sha(folder/(arm+'.mp4'))
    assert q['C']['audio']==ref['clean'] and q['C']['video']==ref['clean_video']
    assert q[arm]['linf']<=.004 and all(math.isfinite(q[arm][m]) for m in ('snr','stoi'))
    r=read(folder/(arm+'-render.json'))
    assert r['clip']==r['subject']==k and r['steps']==40 and r['seed']==42 and r['frames']==cfg['frames']
    assert r['voice']==sha(folder/arm/'vocals.wav')==read(folder/arm/'separation.json')['voice']
    assert r['video']==q[arm]['video']==v and r['audio']==q[arm]['audio']==p['sha']
    for label, audio in [('original',ref['clean']),('matching',p['sha'])]:
        e=t[label][arm]
        assert e['audio']==audio and e['video']==v and math.isfinite(e['confidence'])
    result=dict(clip=k,frames=cfg['frames'],donor=cfg['donor'],updates=50,
                sync={**ref['sync'],arm:t['original'][arm]['confidence']},
                matching={**ref['matching'],arm:t['matching'][arm]['confidence']},
                snr={**ref['snr'],arm:q[arm]['snr']},stoi={**ref['stoi'],arm:q[arm]['stoi']},
                linf=q[arm]['linf'],anchor=ref['archive'])
    if arm=='D':
        result['donors']=donors
    for a in 'MH':
        result[a+'_minus_'+arm]=result['sync'][a]-result['sync'][arm]
        result[a+'_minus_'+arm+'_matching']=result['matching'][a]-result['matching'][arm]
        for m in ('snr','stoi'):
            result[arm+'_minus_'+a+'_'+m]=result[m][arm]-result[m][a]
    return result

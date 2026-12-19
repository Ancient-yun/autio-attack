"""Read the current run over shared SSH, keep verified local archives and a progress page."""
import csv,datetime,html,io,json,math,msvcrt,os,re,statistics,sys,tarfile,time,traceback
from pathlib import PurePosixPath

sys.path.insert(0,os.path.dirname(os.path.realpath(__file__)))
from deploy import D,RUN,HERE,blob,digest,read,remote,sha
from verify import validate

SPEC=read(D/'protocol.json')
REF=read(D/'references.json')
KST=datetime.timezone(datetime.timedelta(hours=9))
LABELS={'waiting':'대기','donor':'원음 확산 경로','PGD':'Flow Bridge 최적화','separation':'보컬 분리',
        'render':'최종 영상 생성','quality':'음질 및 얼굴 측정','SyncNet':'SyncNet','archive':'저장','archived':'원격 완료'}

def clock(stamp):
    return datetime.datetime.fromtimestamp(stamp,KST).strftime('%Y-%m-%d %H:%M:%S')

def write(path,data):
    tmp=path.with_name(path.name+'.partial')
    tmp.write_bytes(data)
    os.replace(tmp,path)

def confirm(k,meta):
    folder=D/'out'/k
    record=validate(folder,k,REF[k],SPEC,sha(D/'protocol.json'))
    assert record==read(folder/'relative.json') and all(meta[key]==x for key,x in record.items())

def fetch(k,meta):
    assert re.fullmatch('[0-9]{4}',k) and k in REF and k==meta['clip']
    assert re.fullmatch('[0-9a-f]{64}',meta['sha256'])
    pack=D/'archives'/(k+'.tgz')
    receipt=pack.with_suffix('.json')
    if receipt.exists() and read(receipt)==meta and pack.exists() and (D/'out'/k/'P.mp4').exists():
        return
    if not pack.exists() or sha(pack)!=meta['sha256']:
        data=remote('cat archives/'+k+'.tgz',timeout=220)
        if digest(data)!=meta['sha256']:
            raise IOError('SHA-256 mismatch for '+k)
        write(pack,data)
    with tarfile.open(pack,'r:gz') as tf:
        seen=set()
        for m in tf.getmembers():
            p=PurePosixPath(m.name)
            assert m.isfile() and re.fullmatch('[a-zA-Z0-9_./-]+',m.name) and not p.is_absolute()
            assert '..' not in p.parts and str(p)==m.name and m.name not in seen
            assert p.parts[:2]==('out',k) or m.name in [f'logs/{n}-{k}.log' for n in ('quality','sync','sep')]
            seen.add(m.name)
        tf.extractall(D,filter='data')
    confirm(k,meta)
    write(receipt,blob(meta))
    print('Verified',k,meta['sha256'],flush=True)

def table(head,rows):
    def line(tag,row):
        return '<tr>'+''.join('<'+tag+'>'+str(x)+'</'+tag+'>' for x in row)+'</tr>'
    return '<div class="tbl"><table><thead>'+line('th',head)+'</thead><tbody>'+''.join(line('td',r) for r in rows)+'</tbody></table></div>'

def report(d):
    verified=d['verified']
    n=len(verified)
    obs=[d['archives'][k] for k in verified]
    fields=['M_minus_P','H_minus_P','M_minus_P_matching','H_minus_P_matching','P_minus_M_snr',
            'P_minus_H_snr','P_minus_M_stoi','P_minus_H_stoi']
    results=[]
    out=io.StringIO()
    writer=csv.writer(out)
    writer.writerow(['clip','frames','SyncNet_C','SyncNet_M','SyncNet_H','SyncNet_P','SNR_P','STOI_P',*fields])
    for x in obs:
        writer.writerow([x['clip'],x['frames'],*[x['sync'][a] for a in 'CMHP'],x['snr']['P'],x['stoi']['P'],*[x[f] for f in fields]])
    write(D/'paired.csv',out.getvalue().encode('utf-8-sig'))
    for f,label in zip(fields,['원음 SyncNet · M−P','원음 SyncNet · H−P','처리 음성 SyncNet · M−P','처리 음성 SyncNet · H−P',
                              'SNR · P−M (dB)','SNR · P−H (dB)','STOI · P−M','STOI · P−H']):
        xs=[x[f] for x in obs]
        if xs:
            results.append([label,f'{statistics.mean(xs):+.5f}',sum(v>0 for v in xs),xs.count(0),sum(v<0 for v in xs)])
    by_slot=[]
    for slot,w in d['workers'].items():
        k=w['current']
        status='실행 중' if w['active'] else ('종료' if w['exit']==0 else '확인 필요')
        ids=SPEC['slots'][slot]
        phase=LABELS[d['clips'][k]['stage']] if k else '—'
        by_slot.append([slot,status,k or '—',phase,str(sum(a in verified for a in ids))+' / '+str(len(ids)),clock(w['stamp'])[11:]])
    rows=[]
    for k,item in sorted(d['clips'].items(),key=lambda pair:(pair[0] not in verified,pair[1]['stage']=='waiting',pair[0])):
        v=k in verified
        entry=d['archives'].get(k,{})
        link=f'<a href="out/{k}/P.mp4">{k} ▶</a>' if v else k
        audio=f'<a href="out/{k}/P/050.wav">WAV</a>' if v else '—'
        rows.append([link,item['slot'],'검증 완료' if v else LABELS[item['stage']],
                     f"{item['donor']}/{item['n']}",f"{item['updates']}/50",f"{item['P']}/{item['n']}",
                     f"{entry['M_minus_P']:+.3f}" if v else '—',f"{entry['H_minus_P']:+.3f}" if v else '—',audio])
    issue=' · '.join(html.escape(x) for x in d['issues'])
    if not d['online']:issue='원격 조회 실패. 마지막 확인 기록입니다. 계산 중단 여부는 확인되지 않았습니다.'
    status='전체 검증 완료' if d['all_done'] else '진행 상황'
    page=f'''<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
    <title>Pure Flow Bridge · EVAL50</title><style>
    *{{box-sizing:border-box}}body{{background:#f6f8fa;color:#132a43;margin:auto;padding:36px 5%;max-width:1220px;font:15px/1.6 "Segoe UI","Malgun Gothic",sans-serif}}
    h1{{font-size:clamp(26px,4vw,46px);line-height:1.16;letter-spacing:-1px;margin:16px 0}}h2{{margin-top:32px;font-size:22px}}
    .stats{{display:flex;flex-wrap:wrap;gap:20px;padding:19px 23px;background:#123447;border-radius:12px;color:white}}
    .stats div{{flex:1;min-width:155px}}b{{display:block;font-size:25px}}.tbl{{overflow:auto;background:white;border:1px solid #e1e8ee;border-radius:10px}}
    table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;text-align:right;white-space:nowrap}}
    th,td{{padding:10px 14px;border-bottom:1px solid #e6ebee}}th{{background:#e9eff2}}td:first-child,th:first-child{{text-align:left}}
    a,small{{color:#096d64;font-weight:650}}.alert{{color:#ac401c}}small{{letter-spacing:.09em}}p{{color:#476072}}
    </style></head><body><small>TALKINGHEAD-1KH  /  EVAL 50  /  HALLO</small>
    <h1>Pure Flow Bridge · {status}</h1><p>한강에서 마지막으로 확인한 시각은 {clock(d['at'])} KST입니다. <a href="protocol.json">실험 설정</a> · <a href="paired.csv">검증 데이터 CSV</a></p>
    <p class="alert">{issue}</p>
    <div class="stats"><div>로컬 해시 검증<b>{n} / 50</b></div><div>원음 경로 블록<b>{d['donor']} / 404</b></div><div>PGD 갱신<b>{d['updates']} / 2,500</b></div><div>최종 영상 블록<b>{d['P']} / 404</b></div></div>
    <h2>H100 NVL · MIG 1g.24gb × 4</h2>{table(['앱 번호','상태','클립','단계','로컬 검증','최근 기록 KST'],by_slot)}
    <p>확산 인덱스 1·3·5·7에서 입술 영역의 조화 보간 손실만 사용합니다. 각 클립에 PGD 50회, 보폭 0.0002, 최대 변동 0.004, 시드 42를 적용합니다. 최종 영상은 전체 40단계로 생성합니다.</p>
    <h2>클립별 상대평가</h2><p>P는 초반 단계에 집중한 Flow Bridge 단독 조건입니다. M은 MUTE, H는 MUTE와 Flow Bridge를 함께 사용한 기존 조건입니다. 두 변경의 효과를 개별적으로 분리할 수 없습니다. 아래 차이가 양수이면 P가 유리합니다. 검증한 모든 쌍을 동일한 비중으로 반영합니다.</p>
    {table(['지표','평균 차이','P 승','무','P 패'],results) if n else '<p>첫 영상의 평가와 로컬 검증이 끝나면 결과가 표시됩니다.</p>'}
    <h2>50개 원본 길이 클립</h2><p>아래 M−P와 H−P는 같은 원음으로 평가한 SyncNet 신뢰도 차이입니다. 클립 번호를 누르면 해당 영상이 열립니다.</p>
    {table(['클립','앱','단계','원음 경로','PGD','최종 영상','M−P','H−P','음성'],rows)}</body></html>'''
    write(D/'index.html',page.encode())

def tick():
    stamp=D/'health.json'
    try:
        d=json.loads(remote('python3 -B -',(HERE/'snapshot.py').read_bytes()))
        assert d['run']==RUN and sorted(d['clips'])==sorted(REF) and set(d['archives'])<=set(REF)
    except (Exception,SystemExit):
        if stamp.exists():
            old=read(stamp)
            old['online']=False
            write(stamp,blob(old))
            report(old)
        raise
    d.update(verified=[],issues=[],online=True)
    for k,m in sorted(d['archives'].items()):
        try:
            fetch(k,m)
            d['verified'].append(k)
        except (Exception,SystemExit):
            traceback.print_exc()
            d['issues'].append(k+' 로컬 검증 대기')
    for slot,w in d['workers'].items():
        if w['exit'] not in (None,0) or (not w['active'] and w['exit'] is None):
            d['issues'].append(slot+' 종료 상태 확인 필요')
        if w['active'] and d['at']-w['stamp']>900:
            d['issues'].append(slot+' 15분 이상 로그 변화 없음')
    for key in ['updates','donor','P','video']:
        d[key]=sum(c[key] for c in d['clips'].values())
    ended=all(w['exit']==0 for w in d['workers'].values())
    d['all_done']=ended and not d['issues'] and len(d['verified'])==50 and d['video']==50 and d['P']==d['donor']==404 and d['updates']==2500
    if d['all_done']:
        for k,m in d['archives'].items():
            assert sha(D/'archives'/(k+'.tgz'))==m['sha256']
            confirm(k,m)
        for slot in SPEC['slots']:
            path='logs/worker-'+slot+'.log'
            write(D/path,remote('cat '+path))
        write(D/'verified-final.json',blob({k:m['sha256'] for k,m in d['archives'].items()}))
    write(stamp,blob(d))
    report(d)
    print(clock(d['at']),'verified',len(d['verified']),'updates',d['updates'],'blocks',d['donor'],d['P'],d['issues'],flush=True)
    return d['all_done']

if __name__=='__main__':
    for sub in ['archives','out','logs']:
        (D/sub).mkdir(exist_ok=True)
    with (D/'collector.lock').open('a+b') as guard:
        guard.seek(0)
        msvcrt.locking(guard.fileno(),msvcrt.LK_NBLCK,1)
        if sys.argv[1:]==['watch']:
            until=time.monotonic()+24*3600
            while time.monotonic()<until:
                try:
                    if tick():break
                except (Exception,SystemExit):
                    traceback.print_exc()
                time.sleep(90)
        else:
            tick()

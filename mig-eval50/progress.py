"""Build the offline Korean progress page only from captured state and verified pairs."""
import datetime as dt
from html import escape
import csv, io, json, random, statistics

labels={'archived':'전송 대기','failed':'작업 오류','waiting':'대기','separate':'원음 분리','donor':'참조 궤적 생성',
        'H':'Flow Bridge 최적화','M':'MUTE 최적화','separate2':'처리 음성 분리','render C':'원음 영상',
        'render M':'MUTE 영상','render H':'Flow Bridge 영상','audio':'음질·얼굴 측정','sync':'SyncNet 측정','packing':'검증·압축'}
metrics=[('gain','SyncNet · 원음','M − H'),('matching_gain','SyncNet · 각 입력 음성','M − H'),
         ('d_snr','SNR (dB)','H − M'),('d_stoi','STOI','H − M')]

def summarize(xs):
    n=len(xs)
    if n<1:return {}
    avg=statistics.fmean(xs)
    rng=random.Random(42)
    boot=sorted(statistics.fmean(rng.choices(xs,k=n)) for _ in range(4000)) if n>1 else []
    return dict(n=n,mean=avg,ci=[boot[99],boot[3899]] if boot else None,
                wins=sum(x>0 for x in xs),ties=sum(x==0 for x in xs),losses=sum(x<0 for x in xs))

def put(d,name,content):
    p=d/name
    t=p.with_suffix(p.suffix+'.new')
    t.write_text(content,encoding='utf-8')
    t.replace(p)

def render(d,s):
    clips=s['clips']
    pairs={k:s['archives'][k] for k in sorted(s['verified'])}
    n=len(pairs)
    stamp=dt.datetime.fromtimestamp(s['at'],dt.timezone(dt.timedelta(hours=9))).strftime('%Y-%m-%d %H:%M:%S')
    table=[]
    brief={key:summarize([p[key] for p in pairs.values()]) for key,_,_ in metrics}
    put(d,'relative-summary.json',json.dumps(dict(run=s['run'],verified=list(pairs),absent=sorted(set(clips)-set(pairs)),statistics=brief),indent=2))
    csvfile=io.StringIO(newline='')
    export=csv.writer(csvfile,lineterminator='\n')
    export.writerow(['clip','frames','Sync_C','Sync_M','Sync_H','Sync_M-H','Matching_M-H','SNR_M','SNR_H','SNR_H-M','STOI_M','STOI_H','STOI_H-M'])
    for k,v in pairs.items():
        export.writerow([k,v['frames'],*[v['sync'][a] for a in 'CMH'],v['gain'],v['matching_gain'],
            *[x for field in ('snr','stoi') for x in (v['audio']['M'][field],v['audio']['H'][field],v['d_'+field])]])
    put(d,'relative.csv','\ufeff'+csvfile.getvalue())
    for key,name,sign in metrics:
        a=brief[key]
        if not a:continue
        ci=' ~ '.join(f'{x:+.4f}' for x in a['ci']) if a['ci'] else '—'
        table.append(f"<tr><td>{name}</td><td>{sign}</td><td><b>{a['mean']:+.4f}</b></td><td>{ci}</td><td>{a['wins']} / {a['ties']} / {a['losses']}</td></tr>")
    if table:
        summary='<div class="scroll"><table><thead><tr><th>항목</th><th>차이</th><th>평균</th><th>95% 신뢰구간</th><th>H 승 / 무 / 패</th></tr></thead><tbody>'+''.join(table)+'</tbody></table></div>'
    else:summary='<p>검증을 마친 클립부터 비교값을 표시합니다. 아직 평가가 끝난 클립이 없습니다.</p>'
    state='최종 검증 완료' if s['all_done'] else '연결 확인 필요' if not s['online'] else '확인 필요' if s['issues'] else '실험 진행 중'
    alerts=' '.join(escape(x) for x in s['issues'])
    if not s['online']:alerts+=' 마지막으로 확인한 기록입니다. 현재 원격 상태는 알 수 없습니다.'
    pods=[]
    for slot,w in s['workers'].items():
        k=w['current']
        assigned=[c for c in clips.values() if c['slot']==slot]
        stage=labels[clips[k]['phase']] if k else ('종료' if w['exit'] is not None else '얼굴 전처리' if s['faces']<50 else '대기')
        done=sum(1 for v in pairs.values() if v['slot']==slot)
        pods.append(f"<article><small>MIG {slot} · {done} / {len(assigned)}개 검증</small><h3>{k or '—'} &nbsp; {stage}</h3><div>렌더링 {sum(c['blocks'] for c in assigned)} / {sum(c['render_total'] for c in assigned)}블록</div></article>")
    body=[]
    for k in sorted(clips,key=lambda k:(2 if clips[k]['phase']=='waiting' else 1 if k in pairs else 0,k)):
        c=clips[k]
        a=c['updates']
        videos=' '.join(f'<a href="out/{k}/{x}.mp4">{x}</a>' for x in 'CMH') if k in pairs else '—'
        values=''.join('<td>'+ (f'{pairs[k][f]:+.4f}' if k in pairs else '—')+'</td>' for f in ['gain','d_snr','d_stoi'])
        label='로컬 검증 완료' if k in pairs else labels[c['phase']]
        body.append(f"<tr><td><b>{k}</b></td><td>{label}</td><td>{c['frames']}</td><td>{c['blocks']} / {c['render_total']}</td><td>{a['M']} / {a['H']}</td>{values}<td>{videos}</td></tr>")
    counters=''.join(f'<article><small>{name}</small><h2>{v:,} <small>/ {total:,}</small></h2><progress value="{v}" max="{total}"></progress></article>' for name,v,total in [('렌더링 블록',s['blocks'],1616),('PGD 갱신',s['updates'],5000),('평가 영상',s['videos'],150),('E 드라이브 검증',n,50)])
    refresh='' if s['all_done'] else '<meta http-equiv="refresh" content="120">'
    doc=f"""<!doctype html><html lang="ko"><meta charset="utf-8">{refresh}<meta name="viewport" content="width=device-width, initial-scale=1">
<title>MUTE × Flow Bridge | TalkingHead-1KH 50</title>
<style>
*{{box-sizing:border-box}}body{{background:#f4f6f8;color:#182c3f;font:15px/1.65 "Malgun Gothic",sans-serif;font-variant-numeric:tabular-nums;margin:0}}
main{{max-width:1170px;margin:auto;padding:40px 22px 72px}}h1{{font-size:clamp(25px,4vw,38px);letter-spacing:-1.4px;margin:6px 0}}h2{{margin:30px 0 10px;font-size:21px}}h3{{font-size:16px;margin:9px 0}}
small, p,article div{{color:#506479;font-size:14px}}a{{color:#006d66;font-weight:700;text-underline-offset:3px;margin-right:8px}}strong{{color:#007167}}em{{color:#a5420d;font-style:normal}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(213px,1fr));gap:12px;margin:16px 0}}.scroll,article{{border-radius:12px;background:white;border:1px solid #dce3eb}}article{{padding:17px 20px}}article h2{{font-size:29px;margin:5px 0}}progress{{accent-color:#008074;width:100%;height:10px}}
.scroll{{overflow:auto}}table{{width:100%;border-collapse:collapse;white-space:nowrap}}td,th{{padding:11px 14px;text-align:right;border-bottom:1px solid #e7ecf1}}td:first-child,th:first-child,td:nth-child(2),th:nth-child(2){{text-align:left}}th{{background:#eaf0f4;color:#344e63;font-size:13px}}tr:hover{{background:#f2faf8}}
</style><main><strong>TALKINGHEAD-1KH &nbsp; / &nbsp; EVAL 50</strong>
<h1>MUTE와 Flow Bridge 상대평가</h1><strong>{state}</strong> &nbsp; <small>마지막 원격 확인 {stamp} KST · 얼굴 전처리 {s['faces']}/50</small>
<div><em>{alerts}</em></div><div class="grid">{counters}</div>
<p>원본 길이 50개 · 동일 시드 42 · MUTE와 Flow Bridge 각각 PGD 50회 · 최종 영상은 Hallo 확산 40단계<br>
렌더링 블록에는 최적화용 참조 궤적을 포함합니다. 평가 영상은 원음(C), MUTE(M), MUTE에 Flow Bridge를 더한 방법(H) 세 가지입니다.</p>
<h2>한강 MIG 작업 현황</h2><div class="grid">{''.join(pods)}</div>
<h2>검증된 {n}쌍의 상대평가</h2>{summary}
<p>모든 차이는 양수일 때 H가 유리합니다. 원음 기준 SyncNet 신뢰도가 낮아지면 입과 소리의 동기화가 약해졌다는 뜻입니다. 음질은 SNR과 STOI가 높을수록 좋습니다. 절대 기준으로 제외하지 않습니다. 클립별 가중치는 같고 95% 구간은 2쌍부터 클립 단위로 4,000회 재표집해 계산합니다.</p>
<a href="relative.csv">비교표 CSV</a> <a href="protocol.json">실험 설정</a> <a href="health.json">상태 기록</a>
<h2>클립별 진행 상황</h2><div class="scroll"><table><thead><tr><th>클립</th><th>단계</th><th>프레임</th><th>렌더링 블록</th><th>PGD M / H</th><th>Sync M−H</th><th>SNR H−M</th><th>STOI H−M</th><th>영상</th></tr></thead><tbody>{''.join(body)}</tbody></table></div>
<p>{escape(s['run'])} · 원격 상태 수집 간격 2분 · 대시(—)는 미측정 또는 검증 대기</p></main></html>"""
    put(d,'index.html',doc)

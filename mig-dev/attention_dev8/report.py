"""Render the offline Korean report, a single-file edition and a short thread figure."""
from core import *
import io, base64, html, zipfile, shutil, re
from media import encode,legacy,atlas
from collections import Counter
names={'C':'원음','M':'기존 MUTE','H':'MUTE + 조화 보간','R':'원본 특징에서 밀어내기','U':'MUTE + 경계 평균','F':'조화 보간 + STFT'}
notes={
'0036':'음질과 영상 품질을 지키면서 MUTE보다 SyncNet 점수를 낮춘 유일한 클립입니다. 마이크 일부가 입 주변 마스크에 들어갑니다.',
'0077':'음질을 통과했지만 원음 기준으로 MUTE가 앞섭니다. 조건별 WAV로 평가하면 순서가 뒤집힙니다.',
'0065':'MUTE와의 격차가 가장 큽니다. 음질 통과선에는 SNR이 0.58 dB 부족합니다.',
'0020':'SNR이 통과선보다 0.19 dB 낮습니다. U의 SyncNet 점수가 H보다 1.22 낮아 대조군 선택의 영향이 큽니다.',
'0037':'H의 SyncNet 점수가 가장 낮지만 원음 레벨도 가장 낮습니다. SNR과 STOI가 함께 기준에 미달합니다.',
'0040':'H는 M보다 점수를 낮췄습니다. SNR과 STOI가 모두 낮아 음질 손실과 분리해 해석하기 어렵습니다.',
'0047':'가장 긴 영상입니다. STOI는 통과했지만 SNR은 통과선보다 약 3 dB 낮습니다.',
'0058':'원음과 조건별 음성 평가 모두 MUTE가 앞섭니다. H의 SNR과 STOI도 모두 통과선에 못 미칩니다.'}
def pc(v,d=2):return f'{100*v:.{d}f}%'
def signed(v,d=3):return f'{v:+.{d}f}'.replace('-','−')
def n(v,d=3):return f'{v:.{d}f}'.replace('-','−')
def link(k,mode='visual',label=None,frame=0):
    return f'<button type="button" class="clipbtn" data-k="{k}" data-mode="{mode}" data-frame="{frame}">{label or k}</button>'
def table_html(headers,rows,highlight=None):
    tr=[]
    for idx,row in enumerate(rows):
        css=' class="focus"' if idx==highlight else ''
        tr.append(f'<tr{css}>'+''.join(f'<td>{c}</td>' for c in row)+'</tr>')
    return '<div class="scroll"><table><thead><tr>'+''.join('<th scope="col">'+x+'</th>' for x in headers)+'</tr></thead><tbody>'+''.join(tr)+'</tbody></table></div>'
def bar(g):
    color='var(--h)' if g>0 else 'var(--fail)'
    offset='left:25%' if g>=0 else 'right:75%'
    return f'<div class="barcol" style="width:100%"><div class="bar"><i style="{offset};background:{color};width:{min(74,abs(g)*74):.3f}%"></i></div></div>'
def result_table(d):
    rows=[]
    for k,s in sorted(d.items(),key=lambda w:w[1]['H']['sync']-w[1]['M']['sync']):
        a,m,h=s['C'],s['M'],s['H'];g=m['sync']-h['sync']
        rows.append([link(k),n(h['seconds'],2),n(a['sync']),n(m['sync']),n(h['sync']),bar(g),f'<b class="{"ok" if g>0 else "weak"}">{signed(g)}</b>',
            n(h['snr'],2),n(h['stoi'],3),'<b class="ok">통과</b>' if h['passed'] else '<span class="weak">음질 미달</span>'])
    return table_html(['클립','초','C','M','H','M−H 분포','M−H','SNR (dB)','STOI','H 품질'],rows)
def overview(d):
    rows=[]
    for a in ALL:
        q=[s[a] for s in d.values()]
        avg=lambda z:mean(t[z] for t in q)
        wins=sum(t[a]['sync']<t['M']['sync'] for t in d.values())
        rows.append([f'<b>{a}</b>　{names[a]}',n(avg('sync')),n(avg('matching')),f'{wins}/8' if a not in 'CM' else '—',
                     n(avg('snr'),2) if a!='C' else '—',n(avg('stoi')),str(sum(t['passed'] for t in q))+'/8' if a!='C' else '기준',pc(avg('rgb_mae'))])
    return table_html(['조건','SyncNet 원음 ↓','각 WAV ↓','M 대비 승','SNR ↑','STOI ↑','품질','C 대비 픽셀 차이'],rows,2)
def rawtable(d):
    rows=[]
    for k,s in d.items():
        for a in ALL:
            q=s[a]
            rows.append([f'<a href="../out/{k}/{a}.mp4">{k} / {a}</a>',n(q['sync']),n(q['matching']),q['offset'],
                '—' if a=='C' else n(q['snr'],2),n(q['stoi']),pc(q['paired_valid'],0),n(q['upper_drift'],4),
                n(q['lip_ratio'],2)+'배',pc(q['closed_fraction'],1),pc(q['rgb_mae'])])
    return table_html(['원본 MP4','원음','각 WAV','오프셋','SNR','STOI','추적률','상부 이탈','입 움직임','닫힘 비율','픽셀 차이'],rows)
def compare_landing(d,tests):
    return f'''<section id="outcome" class="chapter">
<h2>같은 원음을 붙여 비교하면 6승 2패</h2>
<p>PGD로 처리한 음성을 고정된 Hallo에 넣고 영상을 생성했습니다. 평가할 때는 모든 영상에 똑같은 원음을 붙였습니다. SyncNet 신뢰도가 낮을수록 입과 원음의 일치가 약합니다. <b>M−H가 양수이면 Flow Bridge가 앞섭니다.</b> 점수는 확률이 아닙니다.</p>
{result_table(d)}
<p class="dim">클립 번호를 누르면 비교 영상이 열립니다. 모든 수치는 클립별 원래 길이에서 계산했습니다. 평균은 클립 8개에 같은 가중치를 줬습니다.</p>
<div class="readout"><b>DEV 판정은 보류입니다.</b> 평균 차이 {signed(tests['mean'])}와 6승은 각각 양수, 5승 이상이라는 기준을 충족했습니다. H의 종합 품질은 2개만 통과해 필요한 7개보다 5개 부족합니다. 50개 EVAL은 실행하지 않았습니다.</div>
<p>평균 신뢰도는 원음 <b>4.802</b>, MUTE <b>2.251</b>, Flow Bridge <b>1.884</b>였습니다. 클립별 M−H의 중앙값은 {signed(tests['median'])}입니다. 하나씩 제외한 일곱 클립의 평균은 {signed(min(tests['loo']))}에서 {signed(max(tests['loo']))} 사이였습니다.</p>
<details><summary>표본 8개의 불확실성과 평가 음성의 영향</summary>
<p>크기를 무시하고 승패만 보면 양측 정확 부호검정에서 p={n(tests['sign_p'],4)}입니다. 차이의 크기까지 반영해 클립별 M과 H의 라벨을 바꾼 256개 조합을 모두 계산하면, 절대 평균 차이가 관측치 이상인 경우는 12개였습니다. 교환 가능성을 가정한 양측 부호 반전 검정은 p={n(tests['signflip_p'],4)}입니다. 두 검정이 묻는 질문은 다릅니다. 다중 비교를 보정하지 않은 DEV 탐색 결과이므로, 독립 표본에서의 우월성을 확정할 근거는 부족합니다.</p>
<p>영상별 입력 WAV를 사용한 보조 평가에서는 평균 차이가 +0.462로 7승입니다. {link('0077')}은 원음을 붙이면 −0.074, 각 WAV를 붙이면 +0.193입니다. 두 조건에서 평가 음성까지 달라지는 영향을 피하려고 사전에 정한 원음 기준을 주 결과로 유지했습니다.</p></details>
<h3>조화 보간을 빼도 효과가 남는가</h3>
<p>입 영역의 경계값으로 내부를 채우는 방법을 바꾼 <b>U가 원음 기준 1.778로 가장 낮았습니다.</b> U는 M을 8회, H를 5회 앞섰습니다. U도 종합 품질을 2개만 통과했습니다. 따라서 이 실험에서 MUTE에 추가한 항의 이득을 조화 보간만의 효과로 설명하기는 어렵습니다.</p>
{overview(d)}
<p class="dim">각 WAV는 해당 영상 생성에 사용한 음성과의 신뢰도입니다. F는 MUTE의 특징 손실 없이 조화 보간과 스펙트럼 보존 항만 적용했습니다. 픽셀 차이는 같은 좌표의 RGB 절대차를 전체 밝기 범위로 나눈 평균입니다.</p>
<details><summary>48편의 개별 수치와 원본 영상</summary>{rawtable(d)}<p class="dim">오프셋은 원음 기준 SyncNet이 추정한 프레임 차이입니다. 입 움직임은 원음 영상 대비 비율입니다. 원본 MP4 링크는 E 드라이브의 기존 결과 폴더를 참조합니다.</p></details></section>'''
def gainplot(rows,xname,lab,scale=100):
    vals=[t[xname]*scale for t in rows]; gains=[t['gain'] for t in rows]
    lo=min(0,min(vals));hi=max(0,max(vals));margin=(hi-lo)*.18;lo-=margin;hi+=margin
    X=lambda x:48+(x-lo)*414/(hi-lo)
    Y=lambda y:18+(1.05-y)*206/1.46
    xmin,xmax=48,462
    s=['<svg role="img" aria-label="'+lab+' 및 M−H의 관계" class="plot" viewBox="0 0 488 280">','<text x="8" y="12" font-size="12" font-weight="600">M−H</text>']
    for y in [-.25,0,.5,1]:
        s.append(f'<path d="M48 {Y(y)}H462" stroke="{"#708696" if y==0 else "#dce4e9"}"/><text font-size="11" text-anchor="end" x="41" y="{Y(y)+4}">{y:g}</text>')
    s.append(f'<path d="M{X(0)} 20V224" stroke="#708696" stroke-dasharray="4 3"/>')
    for x in [min(vals),0,max(vals)]:
        s.append(f'<text x="{X(x)}" y="242" font-size="11" text-anchor="middle">{n(x,2) if x else "0"}</text>')
    occ=[]
    for row,x,y in zip(rows,vals,gains):
        u=X(x);v=Y(y);c='#007165' if y>0 else '#a24030'
        for dx,dy in [(9,4),(-39,4),(-15,-10),(-15,19),(9,-10),(-39,19)]:
            l,t=u+dx,v+dy
            if not(49<l<445 and 16<t<227):continue
            if any(abs(l-a)<32 and abs(t-b)<14 for a,b in occ):continue
            if any(l-5<X(o)<l+35 and t-15<Y(g)<t+5 for o,g in zip(vals,gains)):continue
            break
        occ.append((l,t))
        s.append(f'<g><title>{row["clip"]} · {x:.4f}, {y:+.3f}</title><circle cx="{u}" cy="{v}" r="5" fill="{c}"/><text x="{l}" y="{t}" font-size="11.5" font-weight="600">{row["clip"]}</text></g>')
    return ''.join(s)+f'<text x="255" y="267" text-anchor="middle" font-size="13">{lab}</text></svg>'
def sample(k,att):
    # Render a thumbnail from stored measurements, using the original fixed color scale.
    i=att[k]['pairs']['CH']['peak']
    raw=next(itertools.islice(decode(k,'H'),i,i+1))
    with np.load(trace(k),allow_pickle=False) as archive:
        z=archive['H_visual'][i]
    tile=legacy.heat(raw,z,'visual')
    ok,j=cv2.imencode('.jpg',cv2.resize(tile,(380,380),interpolation=cv2.INTER_AREA),[cv2.IMWRITE_JPEG_QUALITY,89])
    assert ok
    a=att[k]['pairs']['CH']['tv_frames'][i]
    return f'''<figure><button data-k="{k}" data-frame="{i}" aria-label="{k}의 {i+1}번째 프레임 보기"><img src="data:image/jpeg;base64,{encode(j)}" alt="{k}의 Flow Bridge 공간 어텐션"></button><figcaption><b>{k}　{i+1}프레임 · {i/25:.2f}초</b>최대 TV {pc(a)} · {shortnotes[k]}</figcaption></figure>'''
shortnotes={'0036':'품질 통과와 승리','0065':'가장 큰 점수 차이','0077':'품질 통과와 패배'}
def mean_gallery(att):
    tiles=[]
    for k in CLIPS:
        with np.load(trace(k),allow_pickle=False) as x:
            avg=x['H_visual'].mean(axis=0,dtype=float)
        i=N[k]//2
        im=next(itertools.islice(decode(k,'H'),i,i+1))
        panel=legacy.heat(im,avg,'visual')
        ok,b=cv2.imencode('.jpg',cv2.resize(panel,(282,282),interpolation=cv2.INTER_AREA),[cv2.IMWRITE_JPEG_QUALITY,88])
        assert ok
        frac=att[k]['arms']['H']['peaks']['mouth']/N[k]
        tiles.append(f'<figure><button data-k="{k}" data-frame="{i}" aria-label="{k} 영상 중간 시점으로 이동"><img alt="{k} 세 번째 조건의 시간 평균 지도" src="data:image/jpeg;base64,{encode(b)}"></button><figcaption><b>{k}</b>　입 주변 최고점 {pc(frac,1)}</figcaption></figure>')
    return '<h3>8개 클립의 시간 평균 지도</h3><div class="atlasgrid">'+''.join(tiles)+'</div><p class="dim">H의 전 프레임 가중치를 화면 좌표별로 평균한 뒤 중간 프레임에 겹쳤습니다. 얼굴 위치를 따로 보정하지 않아 움직이는 부위는 퍼져 보일 수 있습니다. 각 비율은 입 주변에 최고점이 있던 프레임의 비율입니다. 사진을 누르면 해당 클립의 중간으로 이동합니다.</p>'
def temporal(att):
    # Summarize per clip so a 178-frame example cannot dominate a 68-frame example.
    ts=[t['timeline']['CH'] for t in att.values()]
    tv=[q['tv_gap_rho'] for q in ts];js=[q['js_gap_rho'] for q in ts]
    def spark(p,color,hi):
        points=' '.join(f'{240*j/(len(p)-1):.2f},{30-28*v/hi:.2f}' for j,v in enumerate(p))
        return f'<svg width="136" height="28" viewBox="0 0 240 32" preserveAspectRatio="none" style="vertical-align:middle" aria-hidden="true"><path d="M0 30H240" stroke="#cbd9e1"/><polyline fill="none" stroke="{color}" stroke-width="1.65" points="{points}"/></svg>'
    maxima={f:max(max(a[f]) for a in ts) for f in ('tv','js','gap')}
    cells=[]
    for k,t in att.items():
        u=t['timeline']['CH']
        curves=[spark(u[name],color,maxima[name]) for name,color in zip(['tv','js','gap'],['#325baf','#007165','#995332'])]
        cells.append([link(k,'js_lip'),n(N[k]/25,2),*curves,signed(u['tv_gap_rho']),signed(u['js_gap_rho'])])
    tab=table_html(['클립','초','공간 TV','입 주변 JS','입 벌림 차이','TV 상관 ρ','JS 상관 ρ'],cells)
    return f"""<h3>같은 프레임에서 입 벌림도 함께 바뀌었나</h3>
<p>각 클립 안에서 원음 영상과 H의 입 벌림 차이가 큰 시점을 찾아, 공간 어텐션 변화와 음성 토큰 분포 변화가 큰 시점과 비교했습니다. 입 벌림 차이와의 순위상관 중앙값은 <b>공간 TV {signed(np.median(tv))}</b>, <b>입 주변의 입술 경로 JS {signed(np.median(js))}</b>였습니다. JS가 TV보다 높은 클립은 {sum(a>b for a,b in zip(js,tv))}개였습니다.</p>
{tab}
<p class="dim">각 행은 첫 프레임부터 마지막까지입니다. 표에서 열마다 세로축을 고정하고, 가로축은 클립 길이에 맞췄습니다. 원음과 H의 입 벌림은 눈 사이 거리로 나눈 안쪽 입술 세로 간격으로 구하고 음수는 0으로 처리했습니다. 각 시점의 절대차를 사용했으며 시간 지연을 보정하지 않았습니다. 인접 프레임이 서로 연관되므로 프레임 수를 사용한 유의성 검정은 하지 않았습니다.</p>"""
def report_attention(d,att,rows,tests):
    def avg(f):return mean(f(t) for t in att.values())
    area=avg(lambda t:t['area']['mouth'])
    density=avg(lambda t:t['arms']['H']['density']['mouth'])
    hp=sum(t['arms']['H']['peaks']['mouth'] for t in att.values())
    total=sum(N.values())
    mean_change=avg(lambda t:t['pairs']['CH']['change_share']['mouth'])
    avtv={p:avg(lambda t:t['pairs'][p]['tv']) for p in PAIRS}
    stronger=sum(r['tv_margin']>0 for r in rows)
    follows=sum((r['gain']>0)==(r['tv_margin']>0) for r in rows)
    lipfollows=sum((r['gain']>0)==(r['lip_js_margin']>0) for r in rows)
    stats=tests['associations']
    regs=[]
    for r,label in zip(REGIONS,['입 주변','나머지 얼굴','얼굴 밖']):
        regs.append([label,pc(avg(lambda t:t['area'][r]),1),*[n(avg(lambda t:t['arms'][a]['density'][r])) for a in MAIN],
            pc(avg(lambda t:t['arms']['H']['mass'][r])),pc(avg(lambda t:t['pairs']['CH']['change_share'][r])),
            str(sum(t['arms']['H']['peaks'][r] for t in att.values()))])
    regional=table_html(['영역','면적','C 밀도','M 밀도','H 밀도','H 가중치 비중','C↔H 변화 비중','H 최고점 횟수'],regs)
    comparisons=[]
    for k,t in att.items():
        q=t['pairs'];u=t['arms']
        comparisons.append([link(k,'delta'),t['frames'],*[pc(q[p]['tv'],3) for p in PAIRS],*[str(u[a]['peaks']['mouth']) for a in MAIN],
            n(q['CM']['js']['lip']['mouth'],4),n(q['CH']['js']['lip']['mouth'],4),signed(d[k]['M']['sync']-d[k]['H']['sync'])])
    table1=table_html(['클립','프레임','TV C↔M','TV C↔H','TV M↔H','C 최고점','M 최고점','H 최고점','JS C↔M','JS C↔H','M−H'],comparisons)
    pathrows=[]
    for path,title in zip(PATHS,['전체 움직임','얼굴','입술']):
        pathrows.append([title,*[n(avg(lambda t:t['pairs'][p]['js'][path]['all']),5) for p in PAIRS],
            *[n(avg(lambda t:t['pairs']['CH']['js'][path][r]),5) for r in REGIONS]])
    table2=table_html(['음성 경로','전체 C↔M','전체 C↔H','전체 M↔H','C↔H 입 주변','C↔H 기타 얼굴','C↔H 얼굴 밖'],pathrows)
    assoc_table=table_html(['MUTE 대비 추가 변화','스피어만 ρ','양측 순열 p'],[[lab,signed(stats[f]['rho']),n(stats[f]['p'],4)] for f,lab in [('tv_margin','공간 분포 TV'),('lip_js_margin','입 주변의 입술 경로 JS'),('lip_density_margin','입 주변 평균 밀도 H−M'),('rgb_margin','출력 영상 RGB 절대차')]])
    details=f'''<details><summary>클립별 어텐션과 SyncNet 수치</summary>{table1}<p class="dim">최고점은 프레임마다 최고값을 기록한 셀이 입 주변에 있었던 횟수입니다. JS 두 열은 입술 경로에서 입 주변에 해당하는 셀의 평균입니다. 클립 번호를 누르면 세 가지 공간 차이를 볼 수 있습니다.</p></details>'''
    js_ratio=avg(lambda t:t['pairs']['CH']['js']['lip']['mouth'])/avg(lambda t:t['pairs']['CH']['js']['lip']['outside'])
    return f'''<section class="chapter" id="spatial"><h2>화면의 어디에 가중치가 집중됐나</h2>
<p>화면 64×64칸 전체에서 각 위치가 받은 가중치를 집계했습니다. H에서는 <b>{total:,}프레임 중 {hp}개({pc(hp/total,1)})</b>에서 가장 높은 값이 입 주변에 있었고, 나머지 {total-hp}개에서는 얼굴의 다른 부위나 얼굴 밖에 있었습니다.</p>
{mean_gallery(att)}
<h3>원음과 가장 달랐던 세 장면</h3>
<div class="sample">{''.join(sample(k,att) for k in ['0036','0065','0077'])}</div>
<p class="dim">위 세 장은 선택한 클립에서 원음과 H의 공간 분포가 가장 달랐던 시점입니다. 사진을 누르면 같은 프레임의 C·M·H를 비교할 수 있습니다. 절대 가중치가 높은 곳과 가중치 변화가 큰 곳은 다를 수 있습니다.</p>
{regional}
<p><b>입 주변의 최고점 횟수와 평균 밀도는 서로 다른 양상을 보였습니다.</b> 최고점이 입 주변에 있던 프레임은 C 420개, M 419개, H 391개였습니다. 반면 이 영역의 평균 밀도는 1.146~1.149로 세 조건이 비슷했습니다. 입 주변으로 향하던 가중치가 전반적으로 줄었다고 보기는 어렵습니다.</p>
<p>입 주변은 평균 면적이 {pc(area,1)}이며 H의 셀별 어텐션 밀도는 화면 평균의 <b>{n(density)}배</b>였습니다. C에서 H로 바뀔 때 발생한 절대 변화량 중 {pc(mean_change,1)}가 이 영역에 모였습니다. 넓은 영역은 합계가 커지기 쉬워서, 집중도를 비교할 때는 면적을 고려한 밀도를 함께 봐야 합니다.</p>
<p class="dim">피사체의 기준 사진에서 만든 고정 마스크로 영역을 나눴습니다. 경계는 실제 얼굴 움직임을 따라가지 않으며, 0036의 입 주변에는 마이크 일부가 포함됩니다. 히트맵 자체에는 이 경계를 적용하지 않았습니다.</p>
<h3>가중치가 많이 바뀌면 입과 소리도 더 어긋나는가</h3>
<p>원음과의 공간 어텐션 거리(TV)는 평균 M <b>{pc(avtv['CM'],3)}</b>, H <b>{pc(avtv['CH'],3)}</b>였습니다. H의 변화가 더 큰 경우는 {stronger}개입니다. 변화가 큰 쪽과 SyncNet이 낮은 쪽은 {follows}개에서 일치했습니다.</p>
<div class="duo"><figure>{gainplot(rows,'tv_margin','H의 추가 공간 변화량 (TV, %p)')}<figcaption>오른쪽일수록 H가 M보다 원음에서 더 멀어졌습니다. 세로축 0 위는 H가 M을 이긴 경우입니다. 순위상관 ρ = {signed(stats['tv_margin']['rho'])}입니다.</figcaption></figure>
<figure>{gainplot(rows,'lip_js_margin','입 주변 음성 분포의 추가 변화량 (JS, 밀리비트)',1000)}<figcaption>입술 경로의 음성 토큰 분포로 같은 비교를 하면 {lipfollows}개에서 방향이 맞았습니다. 순위상관 ρ = {signed(stats['lip_js_margin']['rho'])}입니다.</figcaption></figure></div>
<div class="readout"><b>히트맵의 변화 크기만으로 승패를 판정할 수 없습니다.</b> {link('0036','delta')}에서 H의 TV는 M보다 작은데도 H가 +0.636 앞섰습니다. {link('0077','delta')}에서는 H의 TV가 더 크지만 M이 0.074 앞섰습니다. 두 클립 모두 음질과 영상 품질을 통과했습니다.</div>
{details}
<h3>음성 경로별로 보면</h3>
<p>원음과 H 사이에서 입술 경로의 음성 토큰 분포 차이는 입 주변이 얼굴 밖의 {js_ratio:.2f}배였습니다. 이 수치는 서로 다른 32개 토큰 가중치의 차이를 측정합니다. 특정 음소나 실제 소리 구간을 가리키는 값으로 해석할 수는 없습니다.</p>
{table2}
<p class="dim">표는 밑이 2인 Jensen–Shannon 발산의 평균이며 단위는 비트입니다. 마지막 세 열은 같은 C↔H 비교를 위치별로 나눈 값입니다. 모델이 공간 마스크를 곱하기 전의 수치라 얼굴 밖의 값도 보입니다.</p>
{temporal(att)}
<details><summary>클립별 차이와 M−H의 상관 분석</summary>{assoc_table}
<p>각 클립에서 C↔H 변화량에서 C↔M 변화량을 빼고, 이 차이와 원음 기준 M−H의 순위상관을 구했습니다. 밀도만 H−M을 직접 사용했습니다. 각 열에 대해 클립 라벨 8! = 40,320개 순열을 모두 사용했습니다. 프레임을 독립 표본으로 세지 않았습니다. 표본이 작고 네 가지 탐색을 함께 했으므로 인과 관계나 일반화의 증거로 쓰기 어렵습니다.</p></details></section>'''

def qualityplot(d):
    X=lambda x:55+(x+55)*10.25
    s=['<svg class="plot" viewBox="0 0 492 309" role="img" aria-label="클립별 원음과 추가 잡음의 RMS 레벨 간격이 SNR입니다.">']
    for v in [-50,-40,-30,-20]:
        s.append(f'<path d="M{X(v)} 18V266" stroke="#d7e1e8"/><text x="{X(v)}" y="282" text-anchor="middle" font-size="12">{v}</text>')
    for j,h in enumerate(sorted([r['H'] for r in d.values()],key=lambda a:-a['snr'])):
        y=32+30*j; a=X(h['noise_db']);b=X(h['clean_db'])
        c='#087467' if h['passed'] else '#a24030'
        s.append(f'<text x="0" y="{y+4}" font-size="13">{h["clip"]}</text><path d="M{a} {y}H{b}" stroke="{c}" opacity=".48" stroke-width="2"/><rect x="{a-4}" y="{y-4}" width="8" height="8" fill="#64778b"/><circle cx="{b}" cy="{y}" r="5" fill="{c}"/><text x="{b+10}" y="{y+4}" font-size="12">{n(h["snr"],1)} dB</text>')
    s.append('<text x="245" y="304" font-size="12" text-anchor="middle">■ 추가 잡음　 ● 원음　 /　 RMS 레벨 (dBFS)</text></svg>')
    return ''.join(s)
def quality(d):
    qrows=[]
    for k,s in sorted(d.items(),key=lambda z:-z[1]['H']['snr']):
        h=s['H']
        qrows.append([link(k,'raw'),n(h['snr'],2),n(h['stoi']),n(h['lip_ratio'],2)+'배',
          '<b class="ok">통과</b>' if h['passed'] else 'SNR'+(' · STOI' if h['stoi']<.95 else '')])
    tq=table_html(['클립','SNR','STOI','입 움직임','품질 판정'],qrows)
    return f'''<section class="chapter" id="quality"><h2>음질을 가른 가장 큰 차이는 원음의 크기였습니다</h2>
<p>H의 추가 잡음 레벨은 −52.81~−50.40 dBFS로 약 2.4 dB 차이였지만, 원음 레벨은 −40.73~−19.45 dBFS로 약 21.3 dB 차이가 났습니다. 같은 크기의 변화도 조용한 음성에서는 상대적으로 크게 들릴 수 있습니다.</p>
<div class="duo"><figure>{qualityplot(d)}<figcaption>막대 양 끝의 차이가 신호 대 잡음비(SNR)입니다. 오른쪽 숫자는 그 차이를 나타냅니다. 초록은 두 음질 기준을 모두 통과한 클립입니다.</figcaption></figure>
<div>{tq}<p class="dim">H를 기준으로 판정했습니다. 입 움직임은 정규화한 입술 좌표의 프레임 간 이동량을 원음 영상과 비교한 비율입니다.</p></div></div>
<p>6개가 SNR 30 dB에 못 미쳤고 그중 원음이 가장 작은 0037·0040·0058은 STOI도 0.95 아래였습니다. M과 H 모두 같은 두 클립만 음질을 통과했습니다. 이 결과만으로 조화 보간 때문에 음질이 나빠졌다고 단정하기 어렵습니다.</p>
<h3>입을 멈추는 효과와는 어떻게 다른가</h3>
<p>H의 입 움직임은 원음 영상의 평균 1.115배였고 6개에서 원음보다 컸습니다. 영상 품질 기준은 H 8개 모두 충족했습니다. 립싱크 점수가 낮아져도 입은 활발하게 움직일 수 있습니다. 이 실험에서는 특정 발음의 입 모양 유지율을 측정하지 않았습니다.</p>
<div class="readout"><b>다음에 확인할 질문</b>은 음질을 맞춘 뒤에도 효과가 남는지입니다. 클립별 음성 크기를 반영한 동일한 음질 예산에서 M·H·U를 비교하고, 미리 정한 세 기준을 다시 확인하는 것이 우선입니다. 현재 결과만으로 EVAL 확대나 조화 보간 채택을 권하기는 어렵습니다.</div></section>'''
def historical():
    check=[]
    for k in ('0036','0077'):
        initial=R/'attention-0036-0077'/(k+'.npz')
        x=maps(k)
        with np.load(initial,allow_pickle=False) as old:
            for a in [*MAIN,*PAIRS]:
                y=old[a+('_peak' if len(a)==1 else '_js')].mean(0)
                v=x[a+'_lip'][16:32]
                assert y.shape==v.shape==(16,64,64)
                check.append(dict(clip=k,arm_or_pair=a,frame0_start=16,frame0_end=31,mae=float(abs(y-v).mean()),max_abs=float(abs(y-v).max())))
    writecsv('overlap-check.csv',check)
    return max(z['max_abs'] for z in check)
def methodology(att):
    q=[s['qa'] for s in att.values()]
    maes=[v for p in q for v in p['mae'].values()]
    count=sum(p['checks'] for p in q)
    overlap=historical()
    assert count==46848 and overlap<.000001
    return f'''<section id="method" class="chapter"><h2>무엇을 측정했나</h2>
<dl class="sourcegrid">
<dt>실험 범위</dt><dd>TH1KH의 DEV 8개 원래 길이, 25fps, 원음 기준 총 895프레임(35.80초)입니다. 6가지 조건의 48편에서 5,370프레임을 모두 디코딩했습니다. 비교 영상에는 패딩 프레임을 넣지 않았습니다.</dd>
<dt>모델 내부</dt><dd>C·M·H 24편의 2,685프레임을 대상으로 한강 GH200에서 저장된 조건을 재생했습니다. 기존 두 클립을 재사용했고, 나머지 여섯 클립의 추가 계측에는 GPU 한 장으로 약 36분 50초가 걸렸습니다. 원래 얼굴과 보컬, 직전 블록 마지막 두 프레임, 난수 상태를 불러와 40단계를 계산했습니다. 내부 어텐션은 그중 확산 인덱스 8·16·24·32에서 수집했습니다. 나머지 R·U·F에는 출력 영상과 픽셀 차이만 있습니다.</dd>
<dt>화면 해석</dt><dd>8개 헤드와 16개 오디오 Transformer 블록, 네 확산 시점을 균등 평균했습니다. 각 층의 지도를 64×64로 맞추고 512×512 전체 시야에 표시합니다. 모든 프레임을 포함하지만 모델의 모든 모듈이나 40개 시점을 전부 평균한 지도는 아닙니다.</dd>
<dt>검증</dt><dd>재구성한 가중치와 V의 곱을 원래 투영 직전 출력과 {count:,}회 대조했습니다. 최대 상대 L2 오차는 {pc(max(p['l2'] for p in q),4)}였습니다. 최초 두 클립에서 앞서 별도로 측정한 17~32프레임의 입술 경로 12개 지도와 대조한 최대 절대차는 {overlap:.2e}였습니다.</dd>
</dl>
<details><summary>PGD와 최종 영상의 관계</summary>
<p>원음에 작은 변화를 더해 Wav2Vec2를 거치는 오디오 조건을 바꿨습니다. Hallo의 가중치는 고정했습니다. H는 MUTE 손실에 입 영역의 잠재 특징을 경계로부터 조화 보간한 목표와 비교하는 항을 더했습니다. PGD에는 다른 사람 사진으로 미리 계산한 원음 경로의 16프레임 블록 하나와 한 시점을 갱신마다 사용했습니다. 최종 평가는 원래 인물과 다시 분리한 보컬을 사용했습니다.</p>
<p>8개 클립 × 5개 처리 조건 × PGD 50회로 총 2,000회입니다. 시드 42, 보폭 0.0002, 최대 변화량 0.004로 제한했습니다. 각 조건의 50번째 갱신 직후 음성을 사용했습니다. 마지막 영상은 40단계 DDIM, CFG 3.5로 생성했습니다. 이 보고서를 만들 때 PGD를 다시 실행하지 않았습니다.</p>
<p><b>원래 실행과 재생의 차이</b>　본실험은 H100 NVL MIG, 이번 계측은 GH200을 사용했습니다. Wav2Vec2의 위치 합성곱과 masked_spec_embed 초기화 경고가 두 실행 모두에서 기록됐습니다. 0~1 범위 영상 텐서에서 원본과 재생의 클립·조건별 평균 절대차는 {min(maes):.6f}~{max(maes):.6f}였습니다. 원본 실행 중에 저장한 어텐션과 완전히 같다고 보장할 수 없습니다.</p></details>
<details><summary>히트맵, 점수와 품질의 정의</summary><ul>
<li><b>공간 어텐션</b>은 조건부 경로의 attn1에서 각 위치가 키로서 받은 확률을 모든 공간 쿼리에 대해 더한 값입니다. 균등한 지도는 모든 위치가 1입니다. 다른 위치를 얼마나 참조했는지 보여 주며, 인과적 기여도나 사람의 시선을 뜻하지 않습니다.</li>
<li><b>TV 거리</b>는 각 프레임에서 합이 1이 되도록 만든 두 공간 지도의 절대차 합을 2로 나눈 값입니다. 여기에 100을 곱해 백분율로 표시합니다. 영역의 변화 비중은 그 영역에서 발생한 절대차 합을 화면 전체의 절대차 합으로 나눴습니다.</li>
<li><b>음성 집중도</b>는 각 헤드에서 32개 음성 토큰 중 가장 큰 확률을 구한 다음 평균한 값입니다. 음성 분포 차이는 같은 위치와 헤드에서 32개 확률 전체의 JS 발산을 계산한 뒤 평균합니다. attn2_0·1·2는 각각 전체 움직임, 얼굴, 입술 경로입니다.</li>
<li><b>영역 구분</b>은 입 마스크가 0.5 이상인 곳, 나머지 중 배경 마스크가 0.5 이상인 곳, 그 외 얼굴 영역 순입니다. 최고점 횟수는 모든 프레임을 합산합니다. 면적·밀도·거리와 점수의 종합 평균에서는 클립에 같은 가중치를 줍니다.</li>
<li><b>음질</b>은 16kHz WAV에서 SNR ≥ 30 dB와 STOI ≥ 0.95를 모두 요구합니다. STOI는 음성 명료도 추정치입니다. 이 기준이 인간 청취에서 차이를 구분할 수 없다는 보장은 없습니다.</li>
<li><b>영상 품질</b>은 양쪽 얼굴 추적률 ≥ 95%, 눈 사이 거리로 정규화한 상부 얼굴 이탈 ≤ 0.035, 상부 움직임이 원음의 25% 이상이어야 합니다. 원음에서 이 움직임이 0.0005 미만이면 마지막 조건을 제외했습니다. 입 닫힘은 정규화한 입술 간격이 0.04 미만인 추적 프레임 비율입니다.</li>
<li><b>재생기</b>는 전체 시야의 WebP 프레임과 16kHz WAV를 사용합니다. 소리는 기본값이 원음입니다. 화면에 표시하는 값은 공통 색 범위에서 8비트로 양자화해 근사하며 범위 밖은 양 끝 색으로 나타냅니다. 수치와 표는 원본 배열로 계산했습니다. MP4에는 모든 조건에 동일한 원음을 붙였습니다.</li>
</ul></details>
<h3>분석 자료</h3>
<div class="files"><a href="media/DEV8-visual.mp4" class="button">8개 연속 비교 영상</a><a href="data/clips.csv" download>클립별 수치</a><a href="data/outcomes.csv" download>48편 성능표</a><a href="data/attention-frames.csv" download>895프레임 어텐션</a><a href="data/all-video-frames.csv" download>픽셀 차이</a><a href="analysis.zip" download>원본 지도와 분석 코드</a><a href="../index.html">기존 진행표</a></div>
<p class="note">재생기와 표는 인터넷 연결 없이 사용할 수 있습니다. MP4·CSV·분석 자료 링크를 사용할 때는 보고서와 함께 저장된 폴더를 유지하세요.</p></section>'''
def build_db(d,att):
    data={}
    for k,t in att.items():
        with (OUT/'data'/(k+'-frames.csv')).open(encoding='utf-8-sig') as f:
            frames=list(csv.DictReader(f))
        scales=load(OUT/'data'/(k+'-scales.json'))
        data[k]=dict(n=N[k],q=d[k],att=t,peak=[z['H_peak_region'] for z in frames],note=notes[k],scales=scales)
    return data
def render(body,db,single=False):
    tpl=read(HERE/'view.html')
    js=read(HERE/'player.js')
    packs=''
    if single:
        packs='\n'.join('<script>'+read(OUT/'media'/(k+'.js'))+'</script>' for k in db)
    return tpl.replace('__BODY__',body).replace('__DB__',json.dumps(db,ensure_ascii=False,separators=(',',':'),allow_nan=False)).replace('__JS__',js).replace('__PACKETS__',packs)
def publish():
    d=load(OUT/'data'/'outcomes.json')
    att={}; combined=[]
    for k in CLIPS:
        stats,r=describe(k,maps(k))
        att[k]=stats
        combined+=r
        for v in load(OUT/'media'/(k+'-videos.json')):
            assert v['sha256']==sha(OUT/'media'/v['file']) and v['frames']==N[k]
        assert (OUT/'media'/(k+'.js')).exists()
        assert sha(folder(k)/(k+'.json'))==load(folder(k)/'done.json')['results'][k]
    assert len(combined)==895 and len(att)==8 and len(d)==8
    writecsv('attention-frames.csv',combined)
    rows,tests=inference(d,att)
    assert math.isclose(HEALTH['mean_gain'],tests['mean']) and not HEALTH['gate']
    assert sum(a['passed'] for a in rows)==2 and [t['clip'] for t in rows if t['passed'] and t['gain']>0]==['0036']
    assert sum(d[k]['U']['sync']<d[k]['M']['sync'] for k in CLIPS)==8
    db=build_db(d,att)
    body=compare_landing(d,tests)+report_attention(d,att,rows,tests)+quality(d)+methodology(att)
    for single,name in [(False,'index.html'),(True,'Flow-Bridge-DEV8.html')]:
        f=OUT/name
        f.write_text(render(body,db,single),encoding='utf-8')
        print('Wrote',f.name,f.stat().st_size,flush=True)
    save(OUT/'data'/'report-data.json',db)
    print(json.dumps(tests,indent=1))
def preview():
    available=[k for k in CLIPS if (OUT/'media'/(k+'.js')).exists()]
    d=load(OUT/'data'/'outcomes.json')
    att={k:load(OUT/'data'/(k+'-attention.json')) for k in available}
    db=build_db(d,att)
    g=np.array([q['M']['sync']-q['H']['sync'] for q in d.values()])
    tests=dict(mean=mean(g),median=np.median(g),loo=[np.delete(g,j).mean() for j in range(8)],
               sign_p=binomtest(int((g>0).sum()),8).pvalue,signflip_p=.046875)
    body=compare_landing(d,tests)+quality(d)
    (OUT/'build'/'layout-test.html').write_text(render(body,{k:db[k] for k in ['0036','0077']},True),encoding='utf8')
    print(available)
if __name__=='__main__':
    if 'preview' in sys.argv:preview()
    if 'publish' in sys.argv:publish()

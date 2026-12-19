"""Bounded, read-only SSH status/collection loop. Never logs in or submits jobs."""
import sys,os,hashlib,tarfile,subprocess,shlex,time,datetime,json,re,html,msvcrt
from pathlib import Path
sys.path.insert(0,str(Path.home()/'mute-local/hangang/connection'))
import hangang as h
RUN="fb-dev8-20261218-0005"
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiment_paths import FLOW, RUNS, ARCHIVES
D=FLOW/RUN
REMOTE=RUNS+'/'+RUN
ARCH=ARCHIVES+'/'+RUN
D.mkdir(parents=True,exist_ok=True)
def log(msg):
    with (D/'transfer.log').open('a',encoding='utf-8') as f:print(datetime.datetime.now().isoformat(timespec='seconds'),msg,file=f)
def fetch(cmd):
    h.check_exe()
    if not h.has_upstream():raise ConnectionError("No upstream")
    command=' '.join(h.SSH+['-T','gdebug02',shlex.quote('set -eu; umask 077; test "$(hostname -s)" = gdebug02; cd '+REMOTE+'; '+cmd)])
    return subprocess.run(h.OPTIONS+['-batch','-T',command],stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,timeout=170,check=True,creationflags=h.NO_WINDOW).stdout
def write(p,content):
    t=p.with_suffix('.part')
    t.write_bytes(content)
    t.replace(p)
def copy(k,phase):
    assert k in ['0036','0047','0077','0065','0037','0058','0020','0040']
    name=k+'-'+phase+'.tgz'
    marker=D/(name+'.verified')
    if marker.exists():return
    digest,src=fetch('python3 package_dev.py '+k).decode().split()
    assert re.fullmatch('[a-f0-9]{64}',digest) and name==src
    buf=fetch('cat '+ARCH+'/'+src)
    assert hashlib.sha256(buf).hexdigest()==digest
    write(D/name,buf)
    with tarfile.open(D/name) as tar:
        assert all(x.isfile() for x in tar)
        tar.extractall(D,filter='data')
    q=json.loads((D/'out'/k/'quality.json').read_text())
    for a in 'CMHRUF':
        assert hashlib.sha256((D/'out'/k/(a+'.mp4')).read_bytes()).hexdigest()==q[a]['video']
    write(marker,digest.encode())
    log('verified '+name)
def page(r,notice):
    out=['<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">']
    if r['finished']!=8 and not notice:out.append('<meta http-equiv="refresh" content="90">')
    out.append("""<title>한강 · Flow Bridge DEV 8</title>
<style>body{margin:auto;padding:4vw;max-width:970px;font:15px/1.7 system-ui,sans-serif;color:#142d36;background:#f6f8fa;word-break:keep-all}a{color:#13665b}small{color:#47626e}h1{font-size:28px;letter-spacing:-.04em}section{display:flex;gap:12px;flex-wrap:wrap}article{flex:1;min-width:150px;background:white;padding:12px;border:1px solid #dce4e8;border-radius:10px}b{display:block;font-size:22px}progress{width:100%;accent-color:#097363}table{width:100%;border-collapse:collapse;white-space:nowrap}th,td{border-bottom:1px solid #dae1e5;padding:9px;text-align:right}th:first-child,td:first-child{text-align:left}div{overflow:auto}h2{font-size:19px;margin-top:24px}.alert{color:#a6401b}</style></head><body><small>TH1KH · DEV 8 &nbsp; / &nbsp; 한강 H100 NVL MIG × 4</small>
<h1>원래 길이로 측정하는 립싱크 변화</h1>""")
    out.append('<p>한강에서 마지막으로 확인한 시각은 '+html.escape(r['at'].replace("T"," "))+' KST입니다.</p>')
    if notice:out.append('<p class="alert">'+html.escape(notice)+'</p>')
    out.append('<section>')
    for key,label,total in [('updates','PGD 갱신',2000),('blocks','확산 블록',427),('videos','최종 영상',48),('finished','평가 완료 클립',8)]:
        out.append(f'<article>{label}<b>{r[key]:,} / {total:,}</b><progress value="{r[key]}" max="{total}"></progress></article>')
    out.append('</section><h2>클립별 진행 상황</h2><div><table><tr><th>클립</th><th>MIG 이름 끝자리</th><th>현재 단계</th><th>갱신</th><th>영상</th><th>M − H</th><th>H 품질</th></tr>')
    names=dict(queued='대기',block='확산 경로',rendered='경로 저장',fit_ready='최적화 준비',endpoint='목표 계산',update='PGD',arm_complete='조건 완료',fit_complete='최적화 완료',separating='보컬 분리',rendering='최종 생성',measuring='품질 평가',complete='완료',sync_pending='SyncNet 확인 필요',stopped='중단 확인 필요')
    for k,row in r['clips'].items():
        info=row['latest']
        stage=names.get(row['phase'],row['phase'])
        if row['phase'] in ('update','rendering','block'):
            if info.get('arm')!='donor':stage+=' '+info.get('arm','')
            if 'total' in info:stage+=f" {info['block']}/{info['total']}"
            elif 'update' in info:stage+=f" {info['update']}/50"
        gain='—' if 'gain' not in row else f"{row['gain']:+.3f}"
        qc='—' if 'audio' not in row else ('통과' if row['audio'] and row['visual'] else '미달')
        vids=' '.join(f'<a href="out/{k}/{a}.mp4">{a}</a>' for a in row['videos'] if (D/'out'/k/(a+'.mp4')).is_file())
        out.append(f"<tr><td>{k}</td><td>{row['slot']}</td><td>{html.escape(stage)}</td><td>{row['updates']}/250</td><td>{vids or str(len(row['videos']))+'/6'}</td><td>{gain}</td><td>{qc}</td></tr>")
    out.append('</table></div><small>확산 블록은 최적화에 쓰는 원음 경로 61개와 최종 영상용 366개를 합산합니다. 클립이 끝나면 복사한 영상에 링크가 생깁니다.</small>')
    if 'gate' in r:
        out.append(f"<h2>DEV 판정 · {'기준 통과' if r['gate'] else '기준 미달'}</h2><p>새 방법의 신뢰도가 더 낮은 클립 {r['wins']}/8개, 평균 차이 {r['mean_gain']:+.3f}, 품질 통과 {r['quality_passes']}/8개입니다.</p>")
    out.append("""<h2>결과를 읽는 방법</h2><p>C는 원음, M은 기존 MUTE, H는 MUTE와 조화 보간을 함께 적용한 조건입니다. R은 원래 특징에서 멀어지는 항, U는 경계 평균 보간, F는 조화 보간과 음질 항만 씁니다.</p><p>같은 원음으로 SyncNet 신뢰도를 측정합니다. M − H가 양수인 클립이 5개 이상이고 평균도 양수이며, H의 음질과 영상 품질이 모두 통과한 클립이 7개 이상이어야 다음 평가로 넘어갑니다.</p><a href="../fb-mig-20261217-2334/index.html">예비 실험 12편과 수치 보기</a></body></html>""")
    write(D/'index.html',''.join(out).encode('utf-8'))
def run():
    stop=time.monotonic()+6*3600
    while time.monotonic()<stop:
        try:
            r=json.loads(fetch('python3 run_summary.py'))
            assert r['run']==RUN and len(r['clips'])==8
            write(D/'progress.json',json.dumps(r,indent=2).encode())
            page(r,'')
            for k,v in r['clips'].items():
                if v['phase'] in ('complete','sync_pending'):copy(k,v['phase'])
            page(r,'')
            log(f"blocks={r['blocks']} updates={r['updates']} verified={r['finished']}")
            if r['finished']==8 or '--once' in sys.argv:return
        except Exception as e:
            log(type(e).__name__)
            if (D/'progress.json').exists():
                page(json.loads((D/'progress.json').read_text()),'현황 갱신이 지연되고 있습니다. 마지막 확인 시각을 참고하세요.')
            if '--once' in sys.argv:raise
        time.sleep(90)
    if (D/'progress.json').exists():page(json.loads((D/'progress.json').read_text()),'6시간 동안의 자동 수집을 마쳤습니다. 마지막 확인 시각을 참고하세요.')
if __name__=='__main__':
    with (D/'tracking.lock').open('ab+') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        run()

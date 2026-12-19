"""Build an offline listening page beside the validated audio files."""
import csv
import json
from pathlib import Path
import sys


def read(path):
    with path.open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def build(base):
    out = base / "results"
    metrics = read(out / "all_audio.csv")
    targets = (("a", "/아/"), ("m", "/m/ · 입 다문 음"), ("schwa", "/ə/ · 중립 모음"))
    cross = read(out / "cross_clean_a_m_schwa.csv")
    lookup = {(r["id"], r["input"]):r for r in cross}
    assert len(metrics) == 258 and len(lookup) == 344
    summaries, items, cards, lines = [], {}, [], []
    for k, label in targets:
        suffix = "" if k == "a" else "_" + k
        summary = json.loads((out / f"audio_summary{suffix}.json").read_text())
        rows = [r for r in cross if r["input"] == k]
        closest = sum(r["closest"] == k for r in rows)
        summary["closest"] = closest
        summary["max_rescore_difference"] = max(float(r["abs_gpu_diff"]) for r in rows)
        summaries.append(summary)
        before, after = [summary[key]["mean"] for key in ("cos_before", "cos_after")]
        cards.append(f"""<section><strong>{label}</strong>
        <div class="number">{before:.3f} → {after:.3f}</div>
        <div class="rail"><b style="width:{after*100}%"></b><i style="left:{before*100}%"></i></div>
        <p>목표가 가장 가까운 결과 <b>{closest} / 86</b></p>
        <p>평균 STOI <b>{summary['stoi']['mean']:.3f}</b> · 평균 SNR <b>{summary['snr_db']['mean']:.1f} dB</b></p>
        <p>STOI가 0.9 미만인 음성 <b>{summary['stoi_under_09']}개</b></p></section>""")
    for row in metrics:
        cid, k = row["id"], row["phone"]
        item = items.setdefault(cid, {"seconds": float(row["seconds"]), "split": row["split"]})
        item[k] = {**row, "closest":lookup[cid,k]["closest"]}
    for cid, item in items.items():
        cells = "".join(f"<td>{float(item[k]['cos_after']):.3f}</td>" for k,_ in targets)
        worst = min(float(item[k]["stoi"]) for k,_ in targets)
        lines.append(f'<tr><td><button data-id="{cid}">{cid}</button></td><td>{item["split"]}</td>'
                     f'<td>{item["seconds"]:.2f}</td>{cells}<td>{worst:.3f}</td></tr>')
    (out / "phone_summary.json").write_text(json.dumps(summaries, indent=2))
    options = "".join(f'<option value="{c}">{c}</option>' for c in items)
    template = """<!doctype html><html lang="ko"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>TH1KH · 세 발음 비교</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f5f6f8;color:#182636;font:15px/1.6 system-ui,sans-serif;word-break:keep-all}
main{max-width:1080px;margin:auto;padding:32px 20px}header{border-top:4px solid #176454;padding:20px 0}
h1{font-size:clamp(23px,4vw,34px);margin:.3em 0;letter-spacing:-.04em}h2{font-size:20px;margin:30px 0 8px}
small,p{color:#49596a}p{margin:6px 0}small{letter-spacing:.04em;font-weight:600}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(280px,100%),1fr));gap:12px}
section,article{background:white;padding:18px;border:1px solid #dfe4e9;border-radius:12px}
.number{font-size:25px;font-variant-numeric:tabular-nums;margin:5px 0}
.rail{position:relative;height:9px;background:#e8edf1;border-radius:4px;margin-bottom:16px}
.rail b{background:#228676;display:block;height:100%;border-radius:4px}
.rail i{position:absolute;top:-3px;height:15px;border-left:3px solid #122935}
article{margin-top:15px;scroll-margin-top:14px}label,button{font-weight:600}
button,select{color:#145c51;background:#f1faf8;border:1px solid #c1ddd5;border-radius:6px;padding:6px 12px;cursor:pointer}
audio{display:block;width:100%;height:40px;margin:6px 0}.player{margin-top:14px}a{color:#176454}
table{width:100%;white-space:nowrap;border-collapse:collapse;text-align:right;font-variant-numeric:tabular-nums}
td,th{padding:8px 10px;border-bottom:1px solid #e6eaed}th{background:#eaf0f3;position:sticky;top:0}
.scroll{max-height:480px;overflow:auto;background:white}tr:hover{background:#f0f7f5}
</style><main>
<header><small>TH1KH &nbsp; / &nbsp; STUDY 1 &nbsp; / &nbsp; HANGANG</small>
<h1>같은 음성 86개에 세 가지 발음을 목표로 적용한 결과</h1>
<p>원본 617.907초 · 발음별 86개 · 생성 음성 258개 · 16 kHz · 원본 길이 유지</p>
<p>Wav2Vec2가 음성을 표현하는 방식이 목표 발음과 얼마나 가까워졌는지 비교했습니다.
실제 입 모양 고정 여부는 영상에서 별도로 확인해야 합니다.</p></header>
<h2>목표 발음과의 평균 코사인 유사도</h2>
<p>검은 선은 원음, 초록색 막대 끝은 처리 후의 값입니다. 각 클립의 12개 층과 모든 프레임에서 유사도를 구한 뒤 클립별로 같은 가중치를 줬습니다.</p>
<div class="grid">__CARDS__</div>
<p>‘가장 가까운 결과’는 저장한 음성을 세 가지 합성 발음과 다시 비교해 목표 발음의 유사도가 가장 높았던 횟수입니다.
같은 인코더를 이용한 검사라서 독립적인 발음 인식률이나 영상 성공률로 해석할 수 없습니다.</p>
<article id="listen"><label>클립 선택 &nbsp;<select id="clip">__OPTIONS__</select></label> <span id="info"></span>
<div id="players"></div><p>원음과 각 처리본을 번갈아 들어 보세요. STOI는 말소리 명료도 추정값이며 1에 가까울수록 원음에 가깝습니다.
SNR은 신호와 추가된 잡음의 전력비입니다. 두 수치 모두 청취 평가를 대신하지 않습니다.</p></article>
<h2>클립별 결과</h2><p>번호를 누르면 해당 음성으로 이동합니다. 발음 열은 처리 후의 목표 유사도입니다.</p>
<div class="scroll"><table><thead><tr><th>클립</th><th>구분</th><th>길이(초)</th><th>/아/</th><th>/m/</th><th>/ə/</th><th>최저 STOI</th></tr></thead>
<tbody>__ROWS__</tbody></table></div>
<h2>실험 조건</h2><p>기존 파일럿과 같은 합성 목표의 크기를 원음에 맞췄습니다. PGD 200회, 최대 변화량 0.004, 한 단계 변화량 0.0002, STFT 가중치 5, 초기 시드 0입니다.
목표를 향한 변화를 확인한 위치는 보컬 분리 및 영상 생성 전입니다. 평가용 50개와 개발용 36개를 함께 표시했습니다.</p>
<p><a href="results/all_audio.csv">전체 음성 지표 CSV</a> · <a href="results/phone_summary.json">발음별 요약 JSON</a></p>
</main><script>
const data=__DATA__, labels={clean:'원음',a:'/아/',m:'/m/',schwa:'/ə/'};
const sel=document.getElementById('clip'), players=document.getElementById('players');
function choose(id){
 sel.value=id;const row=data[id]; document.getElementById('info').textContent=' · '+row.split+' · '+row.seconds.toFixed(3)+'초';
 players.replaceChildren();
 for (const k of Object.keys(labels)){
 const block=document.createElement('div'),name=document.createElement('div'),audio=document.createElement('audio');
 block.className='player'; name.textContent=labels[k]+(k==='clean'?'':' · STOI '+(+row[k].stoi).toFixed(3)+' · SNR '+(+row[k].snr_db).toFixed(1)+' dB · 가장 가까운 목표 '+labels[row[k].closest]);
 audio.controls=true;audio.preload='none';audio.src=(k==='clean'?'inputs/'+id+'_clean':(k==='a'?'results/audio/':'results/extra/'+k+'/')+id+'_art_'+k)+'.wav';
 audio.onplay=()=>{for(const x of document.querySelectorAll('audio'))if(x!==audio)x.pause()};
 block.append(name,audio);players.append(block);
 }}
sel.onchange=()=>choose(sel.value);document.querySelectorAll('[data-id]').forEach(btn=>btn.onclick=()=>{choose(btn.dataset.id); document.getElementById('listen').scrollIntoView()});choose('0072');
</script></html>"""
    (base / "phones.html").write_text(template.replace("__DATA__", json.dumps(items, allow_nan=False))
        .replace("__ROWS__", "".join(lines)).replace("__CARDS__", "".join(cards))
        .replace("__OPTIONS__", options), encoding="utf-8")


if __name__ == "__main__":
    build(Path(sys.argv[1]))

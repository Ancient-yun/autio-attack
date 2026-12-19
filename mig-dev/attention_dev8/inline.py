"""Small self-contained clip selector and chart for the thread."""
from report import *
HEAD="""<!doctype html><html lang="ko"><meta charset="utf-8"><style>
*{box-sizing:border-box}body{font:14px/1.5 var(--font-sans,system-ui,sans-serif);font-variant-numeric:tabular-nums;color:var(--foreground,#213b50);margin:0;word-break:keep-all}
button,input{font:inherit;cursor:pointer;color:inherit}button{border:1px solid var(--border,#cedae0);background:none;padding:5px 9px;border-radius:6px}button:hover{background:var(--secondary,#eef5f8)}
:focus-visible{outline:2px solid var(--ring,#208773);outline-offset:1px}
p{margin:5px 0}.small{font-size:12px;color:var(--muted-foreground,#526779)}
.three{display:grid;grid-template-columns:repeat(3,1fr);text-align:center;font-size:13px;margin:4px 0 5px;font-weight:600}
#still{display:block;width:100%;aspect-ratio:3/1;border-radius:var(--radius,8px);cursor:pointer}
.flex{display:flex;gap:9px;align-items:center;justify-content:space-between}.ramp{height:8px;width:95px;display:inline-block;margin:0 5px;border-radius:2px;background:linear-gradient(90deg,#161854,#3146a3,#098bb6,#0cc0a6,#afdf67,#ffee57,#ff8b35,#ef3043)}
.track{margin:9px 0 5px}#progress{width:0;flex:1;margin:0;accent-color:var(--chart-2,#007165)}
.row{display:grid;grid-template-columns:46px minmax(0,1fr) 56px 66px 62px;gap:10px;align-items:center;padding:4px 6px;text-align:right;font-size:13px;min-height:29px;width:100%;border:1px solid transparent;line-height:1.3}
.row span:first-child{text-align:left}.row[aria-pressed=true]{background:var(--secondary,#ebf3f9);border-color:var(--border,#cedae0);font-weight:650}
.trackbar{position:relative;height:11px}.trackbar:before{content:'';position:absolute;top:-6px;bottom:-6px;left:25%;border-left:1px solid var(--muted-foreground,#8294a5)}.trackbar i{height:100%;position:absolute;top:0;border-radius:2px}.head{font-size:12px;border-bottom:1px solid var(--border,#cedae0);color:var(--muted-foreground,#526779);margin-top:7px}.head span:nth-child(2){grid-column:2/4;text-align:left}
.passed{color:var(--success,#006959);font-weight:650}#caption{margin-top:8px;min-height:24px}.tile{margin-top:6px}#stamp{white-space:nowrap}.title{font-size:15px;line-height:1.4}#play{min-width:68px}
@media(max-width:485px){.row{grid-template-columns:35px minmax(0,1fr) 45px 47px 43px;gap:5px;font-size:12px}.head span:nth-child(2){font-size:11px}.three,.small{font-size:11px}.flex{gap:6px}.ramp{width:60px}.flex.track{font-size:12px}#play{min-width:60px}#stamp{font-size:11px}.title{font-size:13px}}
</style><body><div class="flex"><b class="title" id="title">0036 · 공간 어텐션</b><span class="small">0.82<i class="ramp"></i>1.32</span></div>
<div class="three"><span>원음 C</span><span>MUTE M</span><span>Flow Bridge H</span></div>
<img id="still" alt="첫 열은 원음, 둘째는 MUTE, 셋째는 Flow Bridge의 전체 화면 공간 어텐션입니다.">
<div class="flex track"><button id="play">▶ 재생</button><input type="range" min="0" max="67" value="0" id="progress" aria-label="동영상 프레임"><span id="stamp"></span><button id="sound">소리 켜기</button></div>
<div class="small">화면 평균은 1입니다. 따뜻한 색은 높은 가중치를 뜻합니다. 아래에서 클립을 선택하세요.</div>
<div class="row head"><span>클립</span><span>SyncNet 차이 M−H</span><span>SNR dB</span><span>품질</span></div>
"""
FOOT="""<div class="small" id="caption"></div>
<script>
const f=id=>document.getElementById(id),data=__ITEMS__;
let active,clip,idx,playing=false,last=0,handle,muted=true,audio,first=true;
const el=f('still'),progress=f('progress');
function stop(){playing=false;if(audio)audio.pause();cancelAnimationFrame(handle);f('play').textContent='▶ 재생'}
function frame(j){idx=j;el.src='data:image/webp;base64,'+clip.f[idx];progress.value=idx;f('stamp').textContent=(j+1)+' / '+clip.f.length+' F　'+(idx/25).toFixed(2)+'초'}
function select(k){
 stop();active=k;clip=data[k];
 audio=new Audio('data:audio/wav;base64,'+clip.wav);audio.muted=muted;
 f('title').textContent=k+' · 공간 어텐션';
 f('caption').textContent=clip.desc;
 progress.max=clip.f.length-1;
 first=true;frame(clip.peak);
 document.querySelectorAll('[data-k]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.k===k)));
}
function tick(){if(!playing)return;let n=Math.min(clip.f.length-1,Math.floor(audio.currentTime*25));if(n!==idx)frame(n);if(audio.ended)stop();else handle=requestAnimationFrame(tick)}
async function play(){
 if(playing){stop();return}
 if(first||idx+1===clip.f.length)frame(0);
 first=false;audio.currentTime=idx/25;playing=true;f('play').textContent='Ⅱ 정지';
 try{await audio.play();tick()}catch(e){stop();f('caption').textContent='소리 재생이 제한된 경우 슬라이더로 영상을 탐색하세요.'}
}
f('sound').onclick=()=>{muted=!muted;audio.muted=muted;f('sound').textContent=muted?'소리 켜기':'소리 끄기'};
progress.oninput=()=>{stop();first=false;frame(+progress.value)};
f('play').onclick=el.onclick=play;
document.querySelectorAll('[data-k]').forEach(el=>el.onclick=()=>select(el.dataset.k));
select('0036');
</script></body></html>"""
def inline(test=False):
    outcomes=load(OUT/'data'/'outcomes.json')
    d={};html=HEAD
    for k in sorted(CLIPS,key=lambda k:outcomes[k]['H']['sync']-outcomes[k]['M']['sync']):
        f=OUT/'media'/(k+'-visual.mp4')
        if test and not f.exists():continue
        assert sha(f)==load(OUT/'media'/(k+'-videos.json'))[0]['sha256']
        dest=OUT/'build'/(k+'-inline.json')
        if not dest.exists():
            cap=cv2.VideoCapture(str(f));sequence=[]
            while True:
                ok,im=cap.read()
                if not ok:break
                assert im.shape[:2]==(1280,1584)
                y=703
                strip=np.hstack([im[y:y+512,x:x+512] for x in [16,536,1056]])
                tile=cv2.resize(strip,(672,224),interpolation=cv2.INTER_AREA)
                ok,b=cv2.imencode('.webp',tile,[cv2.IMWRITE_WEBP_QUALITY,63])
                assert ok
                sequence.append(encode(b))
            cap.release()
            assert len(sequence)==N[k]
            save(dest,sequence)
        sequence=load(dest)
        info=load(OUT/'data'/(k+'-attention.json'))
        s=outcomes[k];h=s['H'];g=s['M']['sync']-h['sync']
        stat=info['arms']['H']['peaks']['mouth']
        caption=f"{k}의 H 최고점은 {N[k]}프레임 중 {stat}개에서 입 주변에 있었습니다. 원음 대비 평균 TV는 M {pc(info['pairs']['CM']['tv'])}, H {pc(info['pairs']['CH']['tv'])}입니다."
        from media import sound
        d[k]=dict(f=sequence,wav=sound(k,'C'),peak=info['pairs']['CH']['peak'],desc=caption)
        off='left:25%' if g>0 else 'right:75%'; color='var(--chart-2,#007165)' if g>0 else 'var(--chart-5,#bb4c33)'
        html+=f"""<button data-k="{k}" class="row" aria-pressed="false"><span>{k}</span><span class="trackbar"><i style="{off};width:{abs(g)*74:.3f}%;background:{color}"></i></span><span>{signed(g)}</span><span>{h['snr']:.2f}</span><span class="{'passed' if h['passed'] else ''}">{'통과' if h['passed'] else '미달'}</span></button>"""
    html+=FOOT.replace('__ITEMS__',json.dumps(d,separators=(',',':'),ensure_ascii=False))
    path=OUT/('build/overview-test.html' if test else 'overview.html')
    path.write_text(html,encoding='utf-8')
    print(path.name,len(d),path.stat().st_size)
if __name__=='__main__':inline('test' in sys.argv)

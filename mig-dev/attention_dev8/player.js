/* Offline, frame-indexed video and attention inspector. Data are archived measurements. */
const $=id=>document.getElementById(id);
const keys=['0036','0077','0065','0020','0037','0040','0047','0058'].filter(k=>DB[k]);
const num=(v,d=3)=>Number(v).toFixed(d);
const sg=(v,d=3)=>(v>0?'+':'')+num(v,d).replace('-','−');
const pct=(v,d=1)=>num(v*100,d)+'%';
const slots=['원음 C','MUTE M','Flow Bridge H'];
const abls=['원본에서 밀어내기 R','경계 평균 U','조화 보간 + STFT F'];
const pairs=['C와 M','C와 H','M과 H'];
const modes={
 visual:['공간 어텐션',slots,'밝고 따뜻한 곳일수록 주변 위치에서 더 많은 가중치를 받습니다. 화면 평균은 1입니다.'],
 raw:['생성 영상',slots,'세 조건의 원래 생성 영상입니다. 얼굴, 시드, 재생 시점을 맞췄습니다.'],
 delta:['공간 어텐션 차이',['M − C','H − C','H − M'],'같은 화면 좌표끼리 뺐습니다. 빨강은 증가, 파랑은 감소입니다. 첫 두 열의 바탕은 C, 마지막은 M입니다.'],
 full:['음성 집중도 · 전체 움직임',slots,'전체 움직임 경로에서 가장 높은 음성 토큰 가중치를 표시합니다.'],
 face:['음성 집중도 · 얼굴',slots,'얼굴 경로에서 가장 높은 음성 토큰 가중치를 표시합니다.'],
 lip:['음성 집중도 · 입술',slots,'입술 경로가 각 위치에서 한 음성 토큰에 얼마나 집중했는지 보여 줍니다.'],
 js_full:['음성 분포 차이 · 전체 움직임',pairs,'전체 움직임 경로의 32개 음성 토큰 분포가 두 조건에서 얼마나 다른지 보여 줍니다.'],
 js_face:['음성 분포 차이 · 얼굴',pairs,'얼굴 경로의 음성 토큰 분포 차이입니다. 값이 클수록 두 분포가 다릅니다.'],
 js_lip:['음성 분포 차이 · 입술',pairs,'입술 경로의 음성 토큰 분포 차이입니다. 밝을수록 두 분포가 다릅니다.'],
 rgb:['출력 영상 차이 · C/M/H',pairs,'두 영상의 같은 좌표에서 RGB 절대차를 평균했습니다. 얼굴 이동과 압축 차이도 포함합니다.'],
 ablation:['대조군 생성 영상',abls,'같은 시점의 대조군 세 편입니다. 이 세 조건에서는 내부 어텐션을 수집하지 않았습니다.'],
 rgb2:['출력 영상 차이 · R/U/F',['C와 R','C와 U','C와 F'],'원음 기준 영상 위에 각 대조군의 픽셀 변화를 표시합니다. 색이 밝을수록 RGB 절대차가 큽니다.']
};
const hot=['161854','3146a3','098bb6','0cc0a6','afdf67','ffee57','ff8b35','ef3043'];
const div=['1577eb','5ad6ff','f1f3f5','ffa16e','eb3659'];
function ramp(cols){
 const c=cols.map(h=>[0,2,4].map(a=>parseInt(h.slice(a,a+2),16)));
 return Array.from({length:256},(_,n)=>{let v=(c.length-1)*n/255,i=Math.min(c.length-2,Math.floor(v));return c[i].map((x,b)=>Math.round(x+(c[i+1][b]-x)*(v-i)))});
}
const warm=ramp(hot),signed=ramp(div);
const canv=$('canvas'),ctx=canv.getContext('2d',{alpha:false});
const nav=$('scrub'),sound=$('sound'),loc=$('cursor');
const tmp=document.createElement('canvas');tmp.width=tmp.height=64;
const tctx=tmp.getContext('2d'), tile=tctx.createImageData(64,64);
let clip='',i=0,mode='visual',packet=null,overlay=null,edge=null,imgs=[],playing=false,serial=0;
let audio=null,frameID=null,lastSrc='',ready=false,playId=0,poster=true;
let metric='tv',peakIndex=0;
const measureInfo={
 tv:['TV 거리','각 프레임의 공간 어텐션을 원음과 비교했습니다. 값이 클수록 화면 전체에서 가중치가 더 많이 재분배됐습니다.'],
 js:['JS 발산','입 주변에서 측정한 입술 경로의 음성 토큰 분포 차이입니다. 단위는 비트입니다.'],
 gap:['눈 사이 거리 대비','두 눈 사이 거리를 100%로 두고 입술 안쪽의 세로 간격이 원음과 얼마나 다른지 표시합니다.'],
 rgb:['RGB 절대차','전체 화면에서 원음 대비 RGB 절대차를 평균했습니다. 밝기 범위 255를 100%로 봅니다.']
};
function fmt(v){return metric==='js'?num(v,4):pct(v,2)}
function img(url){
 return new Promise((resolve,reject)=>{let im=new Image();im.onload=()=>resolve(im);im.onerror=reject;im.src=url});
}
function loadScript(k){
 if(window.frameStore[k])return Promise.resolve();
 return new Promise((resolve,reject)=>{let script=document.createElement('script');script.src='media/'+k+'.js';script.onload=resolve;script.onerror=reject;document.head.append(script)});
}
async function layer(p,m){
 const item=p.atlas[m];if(!item)return null;
 const im=await img('data:image/png;base64,'+item.img);
 const c=document.createElement('canvas');c.width=im.width;c.height=im.height;
 const g=c.getContext('2d');g.drawImage(im,0,0);
 return g.getImageData(0,0,c.width,c.height).data;
}
function labels(){
 let item=packet.atlas[mode],isSigned=mode==='delta';
 $('captions').innerHTML=modes[mode][1].map(x=>'<span>'+x+'</span>').join('');
 $('hint').textContent=modes[mode][2]+(mode.startsWith('js_')?' JS 발산의 단위는 비트입니다.':(['full','face','lip'].includes(mode)?' 공간 마스크를 곱하기 전의 값입니다.':''));
 $('legend').hidden=!item;
 $('opacity').disabled=!item;
 if(item){
  $('low').textContent=num(item.lo);$('high').textContent=num(item.hi);
  $('ramp').style.background='linear-gradient(90deg,'+(isSigned?div:hot).map(x=>'#'+x).join(',')+')';
 }
 $('mode').value=mode;
 $('raw').setAttribute('aria-pressed',mode==='raw'?'true':'false');
 $('raw').textContent=mode==='raw'?'어텐션 보기':'생성 영상만';
 $('inspect').textContent='화면을 가리키면 같은 좌표의 값을 비교할 수 있습니다.';
}
function pos(t){return ((Math.floor(t/8)*64)*512+(t%8)*64)*4}
function paint(){
 if(!ready || !imgs[i])return;
 const im=imgs[i],w=im.naturalHeight,s=canv.height;
 const order=mode==='rgb2'?[0,0,0]:(mode==='delta'||mode.startsWith('js_')||mode==='rgb'?[0,0,1]:[0,1,2]);
 const diff=mode==='delta',lut=diff?signed:warm;
 const alpha=Number($('opacity').value)/100,outline=$('outline').checked,base=pos(i);
 ctx.imageSmoothingEnabled=true;
 for(let j=0;j<3;j++){
  ctx.drawImage(im,w*order[j],0,w,w,s*j,0,s,s);
  if(!overlay&&!outline)continue;
  const px=tile.data;
  for(let y=0;y<64;y++)for(let x=0;x<64;x++){
   const n=y*64+x,idx=n*4;
   const z=overlay?overlay[base+(y*512+x)*4+j]:0,c=lut[z];
   const mask=outline&&(edge[n>>3]&(128>>(n&7)));
   px[idx]=mask?255:c[0];px[idx+1]=mask?255:c[1];px[idx+2]=mask?255:c[2];
   const strength=diff ? .06+.80*Math.pow(Math.abs(z/127.5-1),.66) : .31+.48*Math.pow(z/255,.8);
   px[idx+3]=mask?221:(overlay?Math.min(255,strength*alpha/.72*255):0);
  }
  tctx.putImageData(tile,0,0);ctx.drawImage(tmp,s*j,0,s,s);
 }
 const r=DB[clip];
 nav.value=i;loc.setAttribute('x1',1000*i/(r.n-1));loc.setAttribute('x2',1000*i/(r.n-1));
 $('frame').textContent=(i+1)+' / '+r.n+' 프레임';
 $('time').textContent=num(i/25,2)+' / '+num(r.n/25,2)+'초';
 $('mval').textContent=fmt(r.att.timeline.CM[metric][i]);
 $('hval').textContent=fmt(r.att.timeline.CH[metric][i]);
 $('peak').textContent='H 최대 변화 '+(peakIndex+1)+'F';
 $('thispeak').textContent='H 최고점은 '+({'mouth':'입 주변','face':'나머지 얼굴','outside':'얼굴 밖'}[r.peak[i]])+'에 있습니다.';
}
function chart(){
 const r=DB[clip],p=r.att.timeline,max=Math.max(...p.CM[metric],...p.CH[metric])*1.05;
 peakIndex=p.CH[metric].indexOf(Math.max(...p.CH[metric]));
 $('metricname').textContent=measureInfo[metric][0];$('guide').textContent=measureInfo[metric][1];
 $('series').setAttribute('aria-label',measureInfo[metric][1]);
 for(const name of ['CM','CH']){
  $(name+'Path').setAttribute('points',p[name][metric].map((x,j)=>(1000*j/(r.n-1))+','+(63-59*x/max)).join(' '));
 }
 $('axis').textContent=fmt(max);
}
function halt(){
 ++playId; playing=false;if(audio)audio.pause();cancelAnimationFrame(frameID);
 $('play').textContent='▶ 재생';
}
function jump(n){
 poster=false;halt();i=Math.max(0,Math.min(DB[clip].n-1,n));paint();
}
function reaudio(){
 if(audio)audio.pause();
 audio=new Audio('data:audio/wav;base64,'+packet.wav[sound.value==='none'?'C':sound.value]);
 audio.muted=sound.value==='none';audio.preload='auto';audio.playbackRate=+$('speed').value;
}
async function play(){
 if(!ready)return;
 if(playing){halt();return}
 if(poster||i>=DB[clip].n-1){i=0;paint()}poster=false;
 playing=true;const tickID=++playId;
 $('play').textContent='Ⅱ 정지';
 audio.currentTime=i/25;audio.playbackRate=+$('speed').value;
 try{await audio.play()}catch(e){
  if(tickID!==playId)return;
  halt();$('inspect').textContent='자동 재생이 제한됐습니다. 재생 버튼을 다시 누르거나 프레임 슬라이더를 이용하세요.';return;
 }
 function tick(){
  if(!playing||tickID!==playId)return;
  const n=DB[clip].n,t=Math.min(n-1,Math.floor(audio.currentTime*25+1e-4));
  if(t!==i){i=t;paint()}
  if(audio.ended){
   i=n-1;paint();halt();
   if($('sequence').checked&&keys.indexOf(clip)<keys.length-1)choose(keys[keys.indexOf(clip)+1],0,true);
   return
  }
  frameID=requestAnimationFrame(tick);
 }
 tick();
}
function note(k){
 const s=DB[k],q=s.q,t=s.att,p=t.pairs,m=t.arms.H;
 $('clipstats').innerHTML='<b>'+k+'</b> &nbsp; M−H <b>'+sg(q.M.sync-q.H.sync)+'</b> &nbsp; SNR '+num(q.H.snr,2)+' dB &nbsp; STOI '+num(q.H.stoi,3)+' &nbsp; <strong class="'+(q.H.passed?'ok':'weak')+'">'+(q.H.passed?'품질 통과':'음질 미달')+'</strong>';
 $('clipnote').textContent=s.note+' H의 공간 어텐션 최고점이 입 주변에 있던 프레임은 '+m.peaks.mouth+'개입니다. 원음과의 평균 TV 거리는 M '+pct(p.CM.tv,2)+', H '+pct(p.CH.tv,2)+'입니다.';
 $('downloads').innerHTML=['visual','delta','audio'].map((v,j)=>'<a href="media/'+k+'-'+v+'.mp4" download>'+['공간','차이','음성 3경로'][j]+' MP4</a>').join('')+'<a href="data/'+k+'-frames.csv" download>프레임 CSV</a>';
}
async function choose(k,frame=0,run=false){
 if(!DB[k])return;
 if(k!==clip&&clip)poster=false;halt();ready=false;const seq=++serial;clip=k;
 $('loading').hidden=false;$('loading').textContent=k+' 영상을 준비하고 있습니다.';
 document.querySelectorAll('#tabs button').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.k===clip)));
 try{
  await loadScript(k);if(seq!==serial)return;
  const p=window.frameStore[k];packet=p;
  const which=(mode==='ablation'?'abl':'base');
  const source=k+which;
  const loaded=source===lastSrc?imgs:await Promise.all(p[which].map(b=>img('data:image/webp;base64,'+b)));
  if(seq!==serial)return;
  const grid=await layer(p,mode);
  if(seq!==serial)return;
  overlay=grid;imgs=loaded;lastSrc=source;
  edge=Uint8Array.from(atob(p.border),v=>v.charCodeAt(0));
  nav.max=DB[k].n-1;i=Math.min(+nav.max,Math.max(0,frame));
  reaudio();labels();chart();note(k);
  ready=true;paint();$('loading').hidden=true;
  if(run)play();
 }catch(e){
  if(seq!==serial)return;
  $('loading').textContent='영상 자료를 불러오지 못했습니다. 단일 파일 보고서 또는 아래 MP4를 열어 주세요.';console.error(e);
 }
}
function switchLayer(m){if(!modes[m])return;const on=playing;mode=m;choose(clip,i,on)}
$('mode').onchange=e=>switchLayer(e.target.value);
$('raw').onclick=()=>switchLayer(mode==='raw'?'visual':'raw');
$('play').onclick=play;
$('next').onclick=()=>jump(i+1);$('prev').onclick=()=>jump(i-1);
$('peak').onclick=()=>jump(peakIndex);
$('measure').onchange=e=>{metric=e.target.value;if(ready){chart();paint()}};
nav.oninput=()=>jump(+nav.value);
$('speed').onchange=e=>{if(audio)audio.playbackRate=+e.target.value};
$('opacity').oninput=paint;$('outline').onchange=paint;
sound.onchange=()=>{if(!packet)return;const on=playing;halt();reaudio();if(on)play()};
$('series').onclick=e=>{
 const rect=e.currentTarget.getBoundingClientRect();
 jump(Math.round((DB[clip].n-1)*(e.clientX-rect.left)/rect.width))
};
canv.onclick=()=>{if(ready)play()};
canv.onpointermove=e=>{
 if(!ready||!overlay)return;
 const z=canv.getBoundingClientRect();
 const x=Math.max(0,Math.min(191,Math.floor((e.clientX-z.left)*192/z.width)))%64,y=Math.max(0,Math.min(63,Math.floor((e.clientY-z.top)*64/z.height)));
 const g=packet.atlas[mode],o=pos(i)+(512*y+x)*4;
 $('inspect').textContent='열 '+(x+1)+' · 행 '+(y+1)+'　'+modes[mode][1].map((s,j)=>{
  const v=overlay[o+j];return s+' '+(v===0?'≤':v===255?'≥':'')+num(g.lo+(g.hi-g.lo)*v/255,4)
 }).join('　');
};
$('viewer').onkeydown=e=>{
 if(e.target.closest('button,select,input,a'))return;
 if([' ','ArrowRight','ArrowLeft'].includes(e.key)){e.preventDefault();if(e.key===' ')play();else jump(i+(e.key==='ArrowRight'?1:-1))};
};
$('expand').onclick=async()=>{
 const box=$('viewer');
 if(document.fullscreenElement)await document.exitFullscreen();
 else if(box.requestFullscreen){try{await box.requestFullscreen()}catch(e){box.classList.toggle('wide');$('expand').textContent=box.classList.contains('wide')?'축소':'전체 화면'}}
 else {box.classList.toggle('wide');$('expand').textContent=box.classList.contains('wide')?'축소':'전체 화면'}
};
document.onfullscreenchange=()=>{$('expand').textContent=document.fullscreenElement?'축소':'전체 화면'};
$('tabs').innerHTML=keys.map(k=>'<button type="button" data-k="'+k+'">'+k+'</button>').join('');
document.querySelectorAll('[data-k]').forEach(b=>b.onclick=()=>{
 if(!b.closest('#tabs')){$('viewer').scrollIntoView({block:'start'});mode=b.dataset.mode||'visual'}
 poster=false;choose(b.dataset.k,b.dataset.frame?+b.dataset.frame:0)
});
choose(DB['0036']?'0036':keys[0],DB['0036']?DB['0036'].att.pairs.CH.peak:0);

"""Package the frozen paired report with its existing videos for offline review."""
import sys,base64,re
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from deploy import D,read,sha
stem='paired-32'
src=(D/(stem+'.html')).read_text(encoding='utf-8')
metadata=read(D/(stem+'.json'))
assert metadata['summary']['n']==32
assets={}
for r in metadata['clips']:
    k=r['clip']
    for a in 'CMH':
        video=(D/'out'/k/(a+'.mp4')).read_bytes()
        assert sha(video)==read(D/'out'/k/(a+'-render.json'))['video']
        assets[k+a]=base64.b64encode(video).decode('ascii')
assert len(assets)==96
src=src.replace("v.src='out/'+k+'/'+'CMH'[j]+'.mp4';$('link'+j).href=v.src;",
"""const code=k+'CMH'[j]; const el=$('asset-'+code);
if(v.dataset.obj)URL.revokeObjectURL(v.dataset.obj);
const bytes=Uint8Array.from(atob(el.textContent),c=>c.charCodeAt(0));
v.src=URL.createObjectURL(new Blob([bytes],{type:'video/mp4'}));v.dataset.obj=v.src;
$('link'+j).href=v.src;""")
assert "asset-'+code" in src
src=src.replace('<script>\nconst values=', '<!--VIDEO_ASSETS--><script>\nconst values=')
assert '<!--VIDEO_ASSETS-->' in src
src=src.replace('세 영상은 같은 얼굴과 시드로 생성했습니다.', '비교 영상 96편이 이 파일에 포함돼 있습니다. 세 영상은 같은 얼굴과 시드로 생성했습니다.')
src=src.replace('td{padding:11px','td{padding:10px 7px')
src=src.replace('</style>','@media(max-width:900px){table{font-size:12px}td small{display:block;font-size:11px}}\n</style>')
path=D/(stem+'-videos.html')
head,tail=src.split('<!--VIDEO_ASSETS-->')
with path.open('w',encoding='utf-8',newline='\n') as out:
    out.write(head+'\n')
    for code,b64 in assets.items():
        out.write('<script type="application/octet-stream" id="asset-'+code+'">'+b64+'</script>\n')
    out.write(tail)
count=0
with path.open(encoding='utf-8') as f:
    for line in f:
        m=re.fullmatch(r'<script type="application/octet-stream" id="asset-([0-9]{4}[CMH])">([^<]+)</script>',line.strip())
        if m:
            code,b64=m.groups()
            assert base64.b64decode(b64,validate=True)==(D/'out'/code[:4]/(code[4]+'.mp4')).read_bytes()
            count+=1
assert count==96
print(count,'verified',path.stat().st_size,'bytes')

# A smaller edition for viewers capped at 25 MiB. Other clips remain linked on disk.
short=D/(stem+'-review.html')
examples=['0043','0012','0081','0076','0011','0084']
head=head.replace('비교 영상 96편이 이 파일에 포함돼 있습니다.', '대표 6개 클립의 영상 18편을 포함했습니다. 나머지 영상은 로컬 브라우저에서 같은 폴더의 파일로 불러옵니다.')
head=head.replace('<label for="sel">비교할 클립</label>', '<label for="sel">클립 선택 (★ 영상 내장)</label>')
for k in examples:
    head=head.replace('>'+k+' &nbsp;', '>★ '+k+' &nbsp;')
tail=tail.replace('const bytes=Uint8Array.from', '''if(!el){
  v.removeAttribute('src');v.load();v.dataset.obj='';
  const url='out/'+k+'/'+'CMH'[j]+'.mp4';$('link'+j).href=url;
  if(location.protocol==='file:'){v.src=url}
  else{$('status').textContent='전체 영상판을 로컬 브라우저에서 열어 주세요.'}
  return;
}
const bytes=Uint8Array.from''')
with short.open('w',encoding='utf-8',newline='\n') as out:
    out.write(head+'\n')
    for code,b64 in assets.items():
        if code[:4] in examples:
            out.write('<script type="application/octet-stream" id="asset-'+code+'">'+b64+'</script>\n')
    out.write(tail)
print('review',short.stat().st_size)

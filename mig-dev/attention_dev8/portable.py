"""An embedded, all-frame edition that also fits T3's 25 MiB file viewer."""
from report import *
from media import sound
def build():
    src=read(OUT/'index.html')
    mini=read(OUT/'overview.html')
    blob=mini.split(",data=",1)[1]
    inputs=json.JSONDecoder().raw_decode(blob)[0]
    assert set(inputs)==set(CLIPS)
    packet={}
    for k in CLIPS:
        tiles=inputs[k]['f']
        assert len(tiles)==N[k]
        for digit in tiles:
            frame=cv2.imdecode(np.frombuffer(base64.b64decode(digit,validate=True),np.uint8),1)
            assert frame.shape==(224,672,3)
        packet[k]=dict(base=tiles,atlas={},border='',wav={a:sound(k,a) for a in MAIN})
    a=src.index('<select id="mode"')
    b=src.index('<button id="expand">',a)
    src=src[:a]+'''<select id="mode" hidden><option value="visual">공간 어텐션</option></select>
    <button id="raw" hidden>생성 영상만</button>
    <a style="font-size:14px" href="Flow-Bridge-DEV8.html">전체 기능 보고서</a> '''+src[b:]
    src=src.replace('id="meter"','id="meter" style="display:none"')
    src=src.replace('window.frameStore={};','window.frameStore='+json.dumps(packet,separators=(',',':'))+';')
    src=src.replace("mode=b.dataset.mode||'visual'","mode='visual'")
    src=re.sub(r'async function layer\(p,m\)\{.*?\n\}', 'async function layer(){return null}', src, count=1, flags=re.S)
    src=src.replace("let item=packet.atlas[mode],isSigned=mode==='delta';","let item={lo:.82,hi:1.32},isSigned=false;")
    src=src.replace('영상 자료를 불러오지 못했습니다.', '히트맵을 불러오지 못했습니다.')


    src=src.replace('<div id="downloads" class="row"></div>', '''<div id="downloads" class="row"></div>
    <p class="dim" style="font-size:13px">이 파일은 전 구간의 공간 어텐션 영상을 담았습니다. 생성 영상과의 전환, 음성 경로별 히트맵과 좌표별 측정값은 브라우저용 <a href="Flow-Bridge-DEV8.html">전체 기능 보고서</a>에서 볼 수 있습니다.</p>''')

    src=src.replace('화면에 표시하는 값은 공통 색 범위에서 8비트로 양자화해 근사하며 범위 밖은 양 끝 색으로 나타냅니다.', '색상은 공통 눈금을 사용하며 영상에 포함된 히트맵을 작은 화면에 맞춰 축소했습니다.')

    dst=OUT/'report.html'
    dst.write_text(src,encoding='utf8')
    print(dst.name,dst.stat().st_size)
    assert dst.stat().st_size<25*1024*1024
if __name__=='__main__':build()

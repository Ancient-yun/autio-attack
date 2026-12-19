"""Synchronized diagnostic video panels. Read real model measurements, no interpolated time."""
from metrics import *
import imageio_ffmpeg
import subprocess
from PIL import Image,ImageDraw,ImageFont
from functools import lru_cache
ff=imageio_ffmpeg.get_ffmpeg_exe()
cv2.setNumThreads(2)
@lru_cache(None)
def font(size,bold=False):
    return ImageFont.truetype('C:/Windows/Fonts/malgun'+('bd' if bold else '')+'.ttf',size)
def txt(d,x,y,t,s,bold=False,c='#eef5fb',anchor='lm'):
    d.text((x,y),t,font=font(s,bold),anchor=anchor,fill=c)
def palette(hexes):
    colors=np.array([[int(z[i:i+2],16) for i in [4,2,0]] for z in hexes])
    return np.stack([np.interp(np.linspace(0,1,256),np.linspace(0,1,len(col)),col) for col in colors.T],axis=-1).astype('uint8')
hot=palette(['161854','3146a3','098bb6','0cc0a6','afdf67','ffee57','ff8b35','ef3043'])
signed=palette(['1577eb','5ad6ff','f1f3f5','ffa16e','eb3659'])
specs={'visual':(.82,1.32),'full':(.059,.084),'face':(.061,.103),'lip':(.062,.154),'delta':(-.115,.115)}
def heat(image,z,tag):
    lo,hi=specs[tag]
    val=np.clip((cv2.resize(z,(image.shape[1],image.shape[0]),interpolation=cv2.INTER_LINEAR)-lo)/(hi-lo),0,1)
    alpha=(.06+.80*np.abs(val*2-1)**.66 if tag=='delta' else .31+.48*val**.8)[:,:,None]
    rgb=(signed if tag=='delta' else hot)[np.rint(val*255).astype('uint8')]
    return np.ascontiguousarray(np.rint(image*(1-alpha)+rgb*alpha).astype('uint8'))
def template(k,kind):
    side=448 if kind=='audio' else 512
    width=side*3+48
    ycoords=[136+j*(side+55) for j in range(3 if kind=='audio' else 2)]
    height=ycoords[-1]+side+64
    if height%2:height+=1
    img=Image.new('RGB',(width,height),'#0c1926')
    d=ImageDraw.Draw(img)
    txt(d,18,27,'HALLO    /    '+k,22,True,'#81d6cb')
    main=dict(visual='화면 전체  ·  시각적 Attention',audio='음성 토큰에 대한 집중도  ·  경로별 비교',delta='원음과 비교한 시각적 Attention 변화')
    txt(d,237,26,main[kind],23,True)
    d.line((16,53,width-16,53),'#2b4253',1)
    for j,a in enumerate(['원음   C','MUTE   M','Flow Bridge   H']):
        txt(d,18+j*(side+8)+side/2,77,a,23,True,'#ffffff','mm')
    labels={'visual':['실제 생성 영상','각 위치가 받은 시각적 Attention     /     1.00은 화면 평균'],
            'audio':['전체 움직임 경로   ·   attn2_0','얼굴 경로   ·   attn2_1','입술 경로   ·   attn2_2'],
            'delta':['각 위치가 받은 시각적 Attention','왼쪽은 원음 기준 영상     /     가운데 M − C     /     오른쪽 H − C']}
    tags={'visual':[None,'visual'],'audio':PATHS,'delta':['visual','delta']}
    bars=[]
    for top,lab,tag in zip(ycoords,labels[kind],tags[kind]):
        txt(d,16,top-23,lab.replace('−','-'),19,True,'#bfd1de')
        if tag:
            a,b=specs[tag]
            txt(d,width-335,top-22,('감소   ' if tag=='delta' else '')+f'{a:.3f}',17,False,'#daebf7','rm')
            txt(d,width-132,top-22,f'{b:.3f}'+('   증가' if tag=='delta' else ''),17,False,'#daebf7')
            bars.append((top-22,signed if tag=='delta' else hot))
    note={'visual':'전체 화면에 마스크 없이 표시   ·   파랑에서 빨강으로 갈수록 더 많은 가중치를 받았습니다.',
          'audio':'마스크 적용 전   ·   밝은 색은 한 음성 토큰에 대한 높은 가중치입니다. 각 행의 색 눈금이 다릅니다.',
          'delta':'원음 영상 위에 같은 위치의 가중치 차이를 표시했습니다. 빨강은 증가, 파랑은 감소입니다.'}
    txt(d,16,height-34,note[kind],18,False,'#b7cfdf')
    txt(d,width-18,height-34,'25 fps     /     원음 오디오',17,False,'#b7cfdf','rm')
    base=cv2.cvtColor(np.asarray(img),cv2.COLOR_RGB2BGR)
    for y,lut in bars:base[y-6:y+7,width-321:width-146]=cv2.resize(lut[None],(175,13))
    return base,side,ycoords
def panels(k,kind,raw,x):
    base,side,ys=template(k,kind)
    frames_n=CLIPS[k]
    for i in range(frames_n):
        view=base.copy()
        for j,arm in enumerate(ARMS):
            a=raw[arm][i]
            if kind=='visual':
                tiles=[a,heat(a,x[arm+'_visual'][i],'visual')]
            elif kind=='audio':
                a=cv2.resize(a,(side,side),interpolation=cv2.INTER_AREA)
                tiles=[heat(a,x[arm+'_'+tag][i],tag) for tag in PATHS]
            else:
                tiles=[heat(a,x[arm+'_visual'][i],'visual'),
                       raw['C'][i] if arm=='C' else heat(raw['C'][i],x[arm+'_visual'][i]-x['C_visual'][i],'delta')]
            left=16+j*(side+8)
            for y,tile in zip(ys,tiles):view[y:y+side,left:left+side]=tile
        w=view.shape[1]
        cv2.putText(view,f'{i/25:04.2f} s    {i+1:02d} / {frames_n}',(w-254,34),cv2.FONT_HERSHEY_SIMPLEX,.67,(227,237,233),1,cv2.LINE_AA)
        view[-6:,:int(w*(i+1)/frames_n)]=[193,205,65]
        yield view
def encode(k,kind,raw,x):
    target=D/f'{k}-{kind}.mp4'
    path=target.with_suffix('.tmp.mp4')
    v=None
    for i,img in enumerate(panels(k,kind,raw,x)):
        if i==0:
            h,w=img.shape[:2]
            args=[ff,'-nostdin','-hide_banner','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s',f'{w}x{h}','-r','25','-i','-',
                  '-i',str(R/'out'/k/'clean.wav'),'-map','0:v','-map','1:a','-c:v','libx264','-preset','veryfast','-threads','4','-crf','16',
                  '-pix_fmt','yuv420p','-c:a','aac','-b:a','128k','-ar','48000','-af','apad','-t',f'{CLIPS[k]/25:.4f}','-movflags','+faststart',str(path)]
            v=subprocess.Popen(args,stdin=subprocess.PIPE)
        if i==CLIPS[k]//2:
            assert cv2.imwrite(str(D/f'{k}-{kind}.jpg'),cv2.resize(img,(936,round(936*h/w)),interpolation=cv2.INTER_AREA),[cv2.IMWRITE_JPEG_QUALITY,93])
        v.stdin.write(img.tobytes())
    v.stdin.close()
    assert v.wait(timeout=45)==0
    cap=cv2.VideoCapture(str(path))
    assert cap.get(5)==25 and int(cap.get(7))==CLIPS[k]
    assert all(cap.grab() for _ in range(CLIPS[k])) and not cap.grab()
    cap.release()
    subprocess.run([ff,'-v','error','-xerror','-i',str(path),'-map','0:v:0','-map','0:a:0','-f','null','-'],check=True)
    path.replace(target)
    return {'file':target.name,'frames':CLIPS[k],'pixels':[w,h],'sha256':sha(target),'audio':'clean.wav','fps':25}
if __name__=='__main__':
    for k in sys.argv[1:] or CLIPS:
        audit(k)
        raw={a:list(frames(k,a)) for a in ARMS}
        x=arrays(k)
        results=[]
        for kind in ('visual','delta','audio'):
            results.append(encode(k,kind,raw,x))
            print(results[-1],flush=True)
        save(D/(k+'-videos.json'),results)

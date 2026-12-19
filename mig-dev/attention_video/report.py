"""Export offline full-resolution player and small in-thread frame player."""
from metrics import *
import re,base64,zipfile,subprocess,tempfile,imageio_ffmpeg
HERE=Path(__file__).resolve().parent
def code(x):
    return base64.b64encode(x).decode('ascii')
def portable(k,v):
    path=D/f'{k}-{v}.mp4'
    with tempfile.TemporaryDirectory() as folder:
        dest=Path(folder)/path.name
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-nostdin','-loglevel','error','-xerror','-i',str(path),
           '-map','0:v','-map','0:a','-vf','scale=1000:-2:flags=lanczos','-c:v','libx264',
           '-crf','22','-threads','4','-preset','fast','-pix_fmt','yuv420p','-c:a','copy','-movflags','+faststart',str(dest)],check=True)
        cap=cv2.VideoCapture(str(dest))
        assert cap.get(5)==25 and int(cap.get(7))==CLIPS[k]
        assert all(cap.grab() for _ in range(CLIPS[k])) and not cap.grab()
        cap.release()
        return code(dest.read_bytes())
def mini_frames(k):
    v=cv2.VideoCapture(str(D/(k+'-visual.mp4')))
    frames=[]
    while True:
        ok,frame=v.read()
        if not ok:break
        img=cv2.resize(frame,(712,575),interpolation=cv2.INTER_AREA)
        frames.append('data:image/jpeg;base64,'+code(cv2.imencode('.jpg',img,[cv2.IMWRITE_JPEG_QUALITY,81])[1]))
    v.release()
    assert len(frames)==CLIPS[k]
    return frames
def main():
    done=read(D/'done.json')
    assert done['capture_sha']==sha(HERE/'capture.py')
    total=0; stats={}; rec=[]; files=['done.json','capture.log']
    for k in CLIPS:
        assert sha(D/(k+'.json'))==done['results'][k]
        meta=read(D/(k+'.json'))
        s=read(D/(k+'-metrics.json'))
        stats[k]=s
        total+=s['checks']
        rec.extend([info['mean_replay_error'] for info in s['arms'].values()])
        for video in read(D/(k+'-videos.json')):
            assert video['sha256']==sha(D/video['file']) and video['frames']==CLIPS[k]
        files.extend([k+z for z in ('.npz','.json','-frames.csv','-metrics.json','-videos.json')])
    assert total==7680
    qa=f"실제 모델 출력과 복원한 가중치의 곱을 {total:,}회 대조했습니다. 최대 상대 L2 오차는 {max(s['max_l2'] for s in stats.values())*100:.3f}%였습니다. 0~1 픽셀 범위에서 원래 생성 영상 텐서와 재생 텐서의 평균 절대 오차는 조건별 {min(rec):.5f}~{max(rec):.5f}였습니다."
    note=HERE/'finding.txt'
    finding=note.read_text(encoding='utf8').strip() if note.is_file() else ''
    for compact in [True,False]:
        payload={}
        for k,n in CLIPS.items():
            item={'n':n}
            if compact:item['frames']=mini_frames(k)
            else:
                item['stat']=stats[k]
                item['movies']={v:portable(k,v) for v in ('visual','audio','delta')}
                item['poster']={v:'data:image/jpeg;base64,'+code((D/f'{k}-{v}.jpg').read_bytes()) for v in item['movies']}
            payload[k]=item
        tpl=(HERE/'view.html').read_text(encoding='utf8')
        if compact:tpl=re.sub('<!--FULL-->.*?<!--END-->','',tpl,flags=re.S)
        tpl=tpl.replace('__FINDING__',finding).replace('__QA__',qa).replace('__MINI__',json.dumps(compact))
        tpl=tpl.replace('__DATA__',json.dumps(payload,ensure_ascii=False,separators=(',',':'),allow_nan=False))
        out=D/('inline.html' if compact else 'index.html')
        out.write_text(tpl,encoding='utf8')
        print(out.name,out.stat().st_size)
    with zipfile.ZipFile(D/'maps-and-code.zip','w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for p in files:z.write(D/p,p)
        for p in ['README.md','capture.py','environment.sh','launch.sh','metrics.py','videos.py','report.py','view.html','finding.txt']:
            if p!='finding.txt' or note.is_file():
                z.write(HERE/p,'source/'+p)
    with zipfile.ZipFile(D/'maps-and-code.zip') as z:assert z.testzip() is None
    print(qa)
if __name__=='__main__':main()

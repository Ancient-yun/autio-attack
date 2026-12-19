"""Build a standalone offline report, an inline plot, and the numerical supplement."""
from analyze import *
from plates import PALETTE,LIMIT
import base64, zipfile
HERE=Path(__file__).resolve().parent
def encode(data):return base64.b64encode(data).decode('ascii')
def pack_map(x):
    # Only the interactive color layer is quantized. Analysis uses the float arrays.
    lo,hi=float(x.min()),float(x.max())
    assert hi>lo
    quant=np.rint((x-lo)*65535/(hi-lo)).clip(0,65535).astype('<u2')
    return [lo,hi,encode(quant.tobytes())]
def main():
    data=read(D/'metrics.json')
    done=read(D/'done.json')
    assert done['capture_sha']==sha(HERE/'capture.py')
    source={}
    for k in CLIPS:
        assert sha(D/(k+'.json'))==done['results'][k]
        meta=read(D/(k+'.json'))
        assert len(meta['layers'])==16 and set(d[1] for d in meta['dimensions'].values())=={8}
        source[k]=arr(k)
    for mini in (True,False):
        payload={}
        for k in CLIPS:
            x=source[k]
            fields={name:pack_map(v.mean((0,1)) if mini else v) for name,v in x.items()
                    if v.ndim==4 and not name.endswith('_regions') and
                    (not mini or name.endswith(('_peak','_js')))}
            payload[k]={'data':fields,'m':encode(x['mask'].astype('u1').tobytes()),'stat':data[k]}
            if mini:
                im=cv2.imread(str(D/(k+'-C-frame23.png')))
                payload[k]['ref']='data:image/jpeg;base64,'+encode(cv2.imencode('.jpg',im,[cv2.IMWRITE_JPEG_QUALITY,93])[1])
            else:
                payload[k]['ref']='data:image/png;base64,'+encode((D/(k+'-C-frame23.png')).read_bytes())
        content=(HERE/'view.html').read_text(encoding='utf-8')
        if mini:
            import re
            content=re.sub(r'<!--FULL-->.*?<!--END-->','',content,flags=re.S)
        content=content.replace('__MINI__',json.dumps(mini)).replace('__LIMIT__',json.dumps(LIMIT)).replace('__PAL__',json.dumps(PALETTE))
        content=content.replace('__PAYLOAD__',json.dumps(payload,ensure_ascii=False,separators=(',',':'),allow_nan=False))
        (D/('inline.html' if mini else 'index.html')).write_text(content,encoding='utf-8')
    with zipfile.ZipFile(D/'data-and-code.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for f in ['metrics.json','layer-frame.csv','0036.npz','0077.npz','0036.json','0077.json','done.json','capture.log']:
            z.write(D/f,f)
        for f in ['capture.py','launch.sh','environment.sh','check.sh','analyze.py','plates.py','report.py','view.html','README.md']:
            z.write(HERE/f,'code/'+f)
if __name__=='__main__': main()

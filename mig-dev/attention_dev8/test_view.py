"""Prepare a self-contained front-end check using actual media, without a server."""
from report import *
def test():
    # The portable report contains the complete 8-clip data. Use a few frames for layout tests.
    d=load(OUT/'data'/'outcomes.json')
    use=[k for k in ['0036','0077','0020','0037','0040','0047','0058','0065'] if (OUT/'media'/(k+'.js')).exists()]
    att={k:load(OUT/'data'/(k+'-attention.json')) for k in use}
    db=build_db(d,att)
    snippets=[]
    for k in use:
        code=read(OUT/'media'/(k+'.js'))
        item=json.loads(code[code.index('=')+1:-1])
        for arm in ['abl','base']:item[arm]=item[arm][:4]
        for name,q in item['atlas'].items():
            buf=cv2.imdecode(np.frombuffer(base64.b64decode(q['img']),np.uint8),1)
            q['img']=encode(cv2.imencode('.png',buf[:64])[1])
        snippets.append('<script>window.frameStore["'+k+'"]='+json.dumps(item,separators=(',',':'))+';</script>')
        db[k]['n']=4
        for p in PAIRS:
            vals=db[k]['att']['timeline'][p]
            for m in ('gap','tv','js','rgb'):vals[m]=vals[m][:4]
    audit="""<script>
    (async()=>{
     const wait=()=>new Promise(resolve=>requestAnimationFrame(resolve));
     for(let iter=0;iter<80&&!ready;iter++)await wait();
     if(!ready)throw Error('Initialization error');
     for(let item of ['js_lip','delta','ablation','rgb2','raw','face','visual']){
        mode=item;await choose(item==='visual'?'0036':'0077',1);
        if(!ready||imgs.length!==4)throw Error('bad packet '+item);
        if(item!=='raw'&&item!=='ablation'&&(!overlay||overlay.length!==512*64*4))throw Error('missing atlas '+item);
        if(!ctx.getImageData(17,17,1,1).data[3])throw Error('missing pixels');
     }
     $('measure').value='gap';$('measure').dispatchEvent(new Event('change'));
     $('next').click();if(i!==2)throw Error('advance');
     $('prev').click();if(i!==1)throw Error('reverse');
     $('sound').value='M';$('sound').dispatchEvent(new Event('change'));
     $('mode').value='js_lip';$('mode').dispatchEvent(new Event('change'));
     if(document.documentElement.scrollWidth>document.documentElement.clientWidth+2)throw Error('layout overflow');
     console.log('Verified controls and image tiles',Object.keys(DB).length,metric,sound.value);
    })();
    </script>"""
    content=render('',db,False).replace('window.frameStore={};</script>','window.frameStore={};</script>'+''.join(snippets))
    content=content.replace('</body>',audit+'</body>')
    (OUT/'build'/'controls-test.html').write_text(content,encoding='utf8')
if __name__=='__main__':test()

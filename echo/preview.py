from pathlib import Path
import tempfile,subprocess,sys
out=Path('reports/Echo')
source=out/'Echo-Studio.html'
test="""
try{
 for(let capture of ['24','48'])for(let i=0;i<clips.length;i++){
  $('loops').value=capture;$('loops').onchange()
  $('case').selectedIndex=i;$('case').onchange();play(false)
  for(let m of ['full','horizontal','frame']){
    $('model').value=m;$('model').onchange()
    $('seek').value=43;$('seek').oninput();draw(500)
    if(!$('label').textContent ||!$('rd').width||!$('support').textContent)throw Error('readout')
  }
 }
 $('case').selectedIndex=0;$('case').onchange();play(false);mode='full';$('model').value=mode
 for(let x of [room,recon]){
   draw(0);const start=x.cam.position.clone()
   for(let [ev,k] of [['pointerdown',0],['pointermove',60],['pointermove',90],['pointerup',90]]){
      x.canvas.dispatchEvent(new PointerEvent(ev,{clientX:k,shiftKey:k===90}))
   }
   x.canvas.dispatchEvent(new WheelEvent('wheel',{deltaY:70}));draw(0)
   if(x.cam.position.distanceTo(start)<.1)throw Error('camera')
 }
 for(let k of ['waves','points','joints']){$(k).click();draw(0);$(k).click()}
 $('reset').click();at=18;draw(600)
 if(clips[7].meta.full!==20||clips[8].meta.horizontal!==-1||clips[8].meta.full!==60)throw Error('stress events')
 document.title='PASS 54 scene-model-capture combinations and cameras'
}catch(e){document.title='FAIL '+e.message}
"""
def preview(name,inject='',size='1540,988'):
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        page=Path(tmp)/'show.html'
        page.write_text(source.read_text('utf8').replace('/*PROBE*/',inject),'utf8')
        args=['C:/Program Files/Google/Chrome/Application/chrome.exe','--headless','--disable-background-networking',
              '--no-first-run','--disable-sync','--user-data-dir='+tmp+'/profile','--enable-unsafe-swiftshader',
              '--window-size='+size,'--screenshot='+str((out/(name+'.png')).resolve()),'--dump-dom',page.as_uri()]
        proc=subprocess.run(args,capture_output=True,timeout=100,creationflags=subprocess.CREATE_NO_WINDOW)
        title=proc.stdout.split(b'<title>')[-1].split(b'</title>')[0][:100]
        print(name,title,proc.stdout.split(b'id="fault">')[-1].split(b'</div>')[0][:140],flush=True)
        if b'PASS' not in title and b'Ready' not in title:print(proc.stderr[-450:])
        assert proc.returncode==0 and (b'PASS' in title if inject==test else b'Ready' in title)
if __name__=='__main__':
    preview('studio')
    if '--all' in sys.argv:
        preview('browser',test)
        preview('alarm',"at=42;dirty=true;draw(810)")
        preview('wide',"$('camera').selectedIndex=1;reset();draw(340)")
        preview('side',"$('camera').selectedIndex=2;reset();draw(0)")
        preview('mobile','', '430,1390')

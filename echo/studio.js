const data=JSON.parse($('data').textContent),clips=data.clips,labels=data.labels
const rad=V(0,1.53,0),aqua='#67efda',peach='#ffb07d',muted='#94aab9'
const enabled=k=>$(k).getAttribute('aria-pressed')==='true'
let clip=clips[0],at=18,playing=false,mode='full',last=performance.now(),old=-1,dirty=true,recorder=null
const endFrame=()=>clip.frames.length-1
function viewport(id,ai){
 const canvas=$(id)
 const render=new T.WebGLRenderer({canvas,antialias:true,alpha:false,preserveDrawingBuffer:true})
 render.setPixelRatio(Math.min(Math.max(1.25,devicePixelRatio),1.65))
 const world=new T.Scene(),cam=new T.PerspectiveCamera(37,1,.035,80)
 lightStage(world,ai)
 const set=ai?lab(world):loft(world)
 const puppet=actor(world,ai)
 const dots=Array.from({length:24},()=>ball(world,flat(0xffcc77),0,0,0,.028))
 const waves=[]
 if(!ai){
  for(let i=0;i<6;i++)waves.push(mesh(world,new T.TorusGeometry(.18,.006,6,42),new T.MeshBasicMaterial({color:i<3?0x6afffa:0xff9633,transparent:true,opacity:.85})))
 }
 let anchor=null,dx=0,dy=0,zoom=1,pan=V(),preset=0
 function reset(){
   pan.set(0,0,0);dx=dy=0;zoom=1;preset=$('camera').selectedIndex;dirty=true
 }
 canvas.onpointerdown=e=>{if(e.isTrusted)canvas.setPointerCapture(e.pointerId);anchor=[e.clientX,e.clientY]}
 canvas.onpointerup=canvas.onpointercancel=()=>anchor=null
 canvas.onpointermove=e=>{
   if(!anchor)return
   let x=e.clientX-anchor[0],y=e.clientY-anchor[1];anchor=[e.clientX,e.clientY]
   if(e.shiftKey||e.buttons===2){
      pan.addScaledVector(V(1,0,0).applyQuaternion(cam.quaternion),-x*.004*zoom)
      pan.addScaledVector(V(0,1,0).applyQuaternion(cam.quaternion),y*.004*zoom)
   }else{dx-=x*.008;dy+=y*.006}
   dirty=true
 }
 canvas.onwheel=e=>{e.preventDefault();zoom=T.MathUtils.clamp(zoom*Math.exp(.001*e.deltaY),.35,3.2);dirty=true}
 canvas.oncontextmenu=e=>e.preventDefault()
 function draw(j,f,phase){
    let w=canvas.clientWidth,h=canvas.clientHeight
    if(canvas.width!==Math.floor(w*render.getPixelRatio())||canvas.height!==Math.floor(h*render.getPixelRatio())){
       render.setSize(w,h,false);cam.aspect=w/h;cam.updateProjectionMatrix()
    }
    let body=vec(j[0])
    if(ai){set.position.x=body.x;set.position.z=body.z}
    else set(clip.meta)
    puppet.update(j,f.truth,enabled('joints'))
    dots.forEach((o,i)=>{o.visible=enabled('points')&&i<f.p.length;if(o.visible)o.position.copy(vec(f.p[i]))})
    let target=vec(j[2]),beam=target.clone().sub(rad)
    waves.forEach((o,i)=>{
       const t=phase*2-(i<3?0:1)-(i%3)*.041,u=i<3?t:1-t
       o.visible=enabled('waves')&&t>=0&&t<=1
       o.position.lerpVectors(rad,target,u);o.quaternion.setFromUnitVectors(V(0,0,1),beam.clone().normalize())
       if(o.position.distanceTo(cam.position)<1.05)o.visible=false
       o.scale.setScalar(.38+.86*(i<3?u:1-u))
       o.material.opacity=.92-.2*(i%3)
    })
    let focus=V(body.x,.93,body.z),angle=.11,tilt=.135,d=ai?3.88:3.52
    if(preset===1){angle=-.41;tilt=.59;d=8.9;focus=V(0,.84,-3.5)}
    if(preset===2){angle=-Math.PI*.5;tilt=.14;d=4.45}
    if(preset===3){tilt=1.565;angle=0;d=5.8}
    if(preset===4){angle=.6-at*.011;tilt=.14+.17*(1-at/endFrame());d=3.82+.37*Math.sin(at*.04)}
    if(ai)focus.y-=.145
    if(preset!==1){focus.y-=Math.max(0,.65-body.y)*.54;focus.x=.65*body.x+.35*target.x;focus.z=.65*body.z+.35*target.z}
    angle+=dx;tilt=T.MathUtils.clamp(tilt+dy,-.24,1.567);d*=zoom*Math.max(1,.95/cam.aspect)
    focus.add(pan);cam.position.copy(focus).addScaledVector(V(Math.sin(angle)*Math.cos(tilt),Math.sin(tilt),Math.cos(angle)*Math.cos(tilt)),d)
    cam.lookAt(focus);render.render(world,cam)
 }
 return {draw,reset,canvas,cam}
}
const room=viewport('left',false),recon=viewport('right',true)
function chart(id){
 let el=$(id),w=el.clientWidth,h=el.clientHeight
 if(el.width!==w*2||el.height!==h*2){el.width=w*2;el.height=h*2}
 let ctx=el.getContext('2d');ctx.setTransform(2,0,0,2,0,0);ctx.clearRect(0,0,w,h)
 ctx.font='11px Consolas'
 return {ctx,w,h}
}
function line(c,p,color,width=1){
 c.strokeStyle=color;c.lineWidth=width;c.beginPath()
 for(let xy of p)c.lineTo(...xy);c.stroke()
}
function text(c,s,x,y,col=muted){c.fillStyle=col;c.fillText(s,x,y)}
function disc(c,x,y,r,col){c.fillStyle=col;c.beginPath();c.arc(x,y,r,0,2*Math.PI);c.fill()}
const heat=document.createElement('canvas');heat.width=96;heat.height=48
function spectrum(f){
 const raw=atob(f.map),ctx=heat.getContext('2d'),pixel=ctx.createImageData(96,48)
 let profile=Array(96).fill(0),ix=0
 for(let k=0;k<raw.length;k++){
  let i=k%96,j=Math.floor(k/96),v=raw.charCodeAt(k),b=4*(i+96*(47-j))
  if(v>profile[i])profile[i]=v
  if(v>raw.charCodeAt(ix))ix=k
  pixel.data.set([10+Math.max(0,v-180)*3.2,23+v*.87,42+Math.min(150,v*1.12)-Math.max(0,v-204)*2.1,255],b)
 }
 ctx.putImageData(pixel,0,0)
 $('peak').textContent=((ix%96)*data.dr).toFixed(2)+' m'
 $('vr').textContent=((Math.floor(ix/96)-24)*data.dv).toFixed(2)+' m/s'
 for(let name of ['profile','rd']){
  const {ctx:c,w,h}=chart(name),x=32,ww=w-x-10,hh=h-30
  if(name==='rd')c.drawImage(heat,x,7,ww,hh)
  for(let k=0;k<3;k++){
   text(c,name==='rd'?['+4.4',' 0.0','−4.6'][k]:['0 dB','−25','−50'][k],0,13+hh*.48*k)
   line(c,[[x,7+hh*.5*k],[w-9,7+hh*.5*k]],'#779aad44')
  }
  for(let i=0;i<=4;i++)text(c,i*2+(i==4?' m':''),x-3+i*ww*.245,h-5)
  if(name==='profile'){
    const curve=profile.map((v,i)=>[x+i/95*ww,7+hh-v/255*hh])
    line(c,curve,aqua,1.65);c.lineTo(w-10,hh+7);c.lineTo(x,hh+7)
    let grad=c.createLinearGradient(0,0,0,h);grad.addColorStop(0,'#61dfc973');grad.addColorStop(1,'#61dfc900');c.fillStyle=grad;c.fill()
  }
 }
}
function wave(f,phase){
 const {ctx:c,w,h}=chart('path'),r=vec(f.truth[2]).distanceTo(rad)
 $('delay').textContent=(r*2e9/299792458).toFixed(2)+' ns'
 for(let j=0;j<2;j++){
    let y=22+j*29,col=j?peach:aqua
    text(c,j?'RX':'TX',0,y+3,col)
    const pts=Array.from({length:144},(_,i)=>[30+(w-55)*i/143,y+6*Math.sin(i*.42+j*2)])
    line(c,pts,col+'88',1.3)
    let t=j?2-2*phase:2*phase
    if(t>=0&&t<=1)disc(c,30+(w-55)*t,y+6*Math.sin(t*143*.42+j*2),4,col)
 }
 line(c,[[w-22,22],[w-12,22],[w-12,51],[w-22,51]],'#9aafbc')
 text(c,'Chest · '+r.toFixed(2)+' m',0,77);text(c,'60 ms/ns',w-64,77)
 const step=w/3
 for(let i=0;i<3;i++){
   const u=i*step+1;line(c,[[u,116],[u+step*.66,89],[u+step*.66,116],[u+step,116]],peach,1.4)
 }
 text(c,'Chirp · 59.1 µs ramp / 30 µs idle',0,137)
}
function timeline(){
 const {ctx:c,w,h}=chart('track')
 const n=clip.frames.length
 for(let i=0;i<n;i++){
    let v=clip.frames[i][mode].prob[2],b=5+v*24
    c.fillStyle=i<=at?'#67efda':'#3c5667';c.fillRect(i*w/n,(h-b)*.5,Math.max(1,w/n-1.6),b)
 }
 if(clip.meta[mode]>=0){let x=clip.meta[mode]*w/endFrame();c.fillStyle='#ff6467';c.fillRect(x,0,3,h)}
 let x=at*w/endFrame();line(c,[[x,1],[x,h-1]],'white',2);disc(c,x,h/2,4,'white')
}
function refresh(i,f){
 const a=f[mode],prob=a.prob,rank=labels.map((_,k)=>k).sort((l,r)=>prob[r]-prob[l])
 let pct=prob[rank[0]]*100
 $('label').textContent=labels[rank[0]];$('score').textContent=pct.toFixed(1)+'%'
 $('alt').textContent=labels[rank[1]]+' '+(prob[rank[1]]*100).toFixed(1)+'%'
 $('bar').firstElementChild.style.width=pct+'%'
 $('script').textContent='Truth · '+labels[f.actual]
 $('frame').textContent=String(i+1).padStart(3,'0')+' / '+clip.frames.length
 $('seed').textContent='Scene '+clip.meta.seed
 $('err').textContent='Joint error  '+(a.j.reduce((s,p,k)=>s+vec(p).distanceTo(vec(f.truth[k])),0)*100/17).toFixed(1)+' cm'
 $('support').textContent=f.p.length+' detected peaks'
 let alerted=clip.meta[mode]>=0&&i>=clip.meta[mode]
 $('alert').textContent=alerted?'FALL ALERT  ·  '+(clip.meta[mode]*.055).toFixed(2)+' s':'No alert'
 $('alert').className=alerted?'hot':''
 spectrum(f)
}
function draw(now){
 let i=Math.floor(at),f=clip.frames[i],next=clip.frames[Math.min(endFrame(),i+1)]
 let ns=vec(f.truth[2]).distanceTo(rad)*2e9/299792458
 let phase=now/(ns*60)%1
 const mix=(a,b)=>a.map((p,k)=>p.map((v,j)=>v+(b[k][j]-v)*(at-i)))
 if(i!==old||dirty){refresh(i,f);old=i}
 if(playing||dirty||enabled('waves'))room.draw(mix(f.truth,next.truth),f,phase)
 if(playing||dirty)recon.draw(mix(f[mode].j,next[mode].j),f,phase)
 if(playing||dirty){timeline();$('seek').value=at;$('time').textContent=(at*.055).toFixed(2)+' / '+(endFrame()*.055).toFixed(2)+' s'}
 wave(f,phase);dirty=false
}
function play(v){
 playing=v;last=performance.now();$('play').textContent=v?'Ⅱ Pause':'▶ Play';dirty=true
}
function loop(now){
 if(playing){at+=Math.max(0,now-last)*parseFloat($('speed').value)/55;if(at>=endFrame()){at=endFrame();play(false);if(recorder?.state==='recording')recorder.stop()}}
 last=now;draw(now);if(recorder?.state==='recording')composite()
 requestAnimationFrame(loop)
}
function reset(){room.reset();recon.reset();dirty=true}
for(let c of clips)$('case').add(new Option(c.meta.stress||({walk:'Walking',fall:'Forward fall',sit:'Sit down',bend:'Bending',kneel:'Kneeling',turn:'Turning',recline:'Lie down'})[c.meta.script]))
function selectCapture(){clip=($('loops').value==='48'?clips:data.short)[$('case').selectedIndex];$('seek').max=endFrame();dirty=true}
$('loops').onchange=()=>{selectCapture();$('configNote').textContent=$('loops').value==='48'?'Study setting':'Short capture · exploratory'}
$('case').onchange=()=>{selectCapture();at=0;reset();play(true)}
$('play').onclick=()=>{if(at>=endFrame())at=0;play(!playing)}
$('home').onclick=()=>{at=0;play(true)}
$('model').onchange=()=>{mode=$('model').value;dirty=true}
$('seek').oninput=()=>{play(false);at=+$('seek').value}
$('camera').onchange=reset
$('reset').onclick=()=>{$('camera').selectedIndex=0;reset()}
for(let k of ['waves','points','joints'])$(k).onclick=()=>{$(k).setAttribute('aria-pressed',!enabled(k));dirty=true}
for(let [b,panel] of [['leftBig','source'],['rightBig','estimate']])$(b).onclick=()=>document.fullscreenElement?document.exitFullscreen():$(panel).requestFullscreen()
$('methods').onclick=()=>{play(false);$('notes').showModal()}
$('close').onclick=()=>$('notes').close()
window.addEventListener('keydown',e=>{if(e.code==='Space'&&!$('notes').open&&!['BUTTON','SELECT'].includes(document.activeElement.tagName)){e.preventDefault();$('play').click()}})
window.onresize=()=>dirty=true
document.onfullscreenchange=()=>dirty=true
const film=document.createElement('canvas');film.width=1600;film.height=900
function composite(){
 let c=film.getContext('2d')
 c.fillStyle='#09121c';c.fillRect(0,0,1600,900)
 c.font='bold 24px Segoe UI';text(c,'ECHO  /  STUDIO    •    SYNTHETIC RADAR',28,42,aqua)
 text(c,$('alert').textContent,1250,42,$('alert').className?'#ff9988':aqua)
 function fit(el,x,y,w,h){
    const s=Math.min(w/el.width,h/el.height)
    c.drawImage(el,x+(w-s*el.width)/2,y+(h-s*el.height)/2,s*el.width,s*el.height)
 }
 fit($('left'),20,62,770,500);fit($('right'),810,62,770,500)
 text(c,$('script').textContent,28,601,peach)
 text(c,'AI · '+$('label').textContent+'   '+$('score').textContent+'    /    '+$('err').textContent,818,601,aqua)
 c.font='18px Segoe UI'
 for(let [i,id] of ['path','profile','rd'].entries()){
   fit($(id),25+520*i,649,490,204)
   text(c,['Wave travel','Range profile','Range–Doppler'][i],30+520*i,639)
 }
 text(c,mode+'  ·  '+$('loops').value+' loops  ·  '+$('time').textContent+'   /   Offline simulation only. No hardware test.',28,884)
}
$('record').onclick=()=>{
 if(recorder?.state==='recording'){recorder.stop();return}
 if(!window.MediaRecorder||!MediaRecorder.isTypeSupported('video/webm')){$('record').textContent='WebM unavailable';return}
 let chunks=[],stream=film.captureStream(24)
 recorder=new MediaRecorder(stream,{mimeType:'video/webm',videoBitsPerSecond:6000000})
 recorder.ondataavailable=e=>chunks.push(e.data)
 recorder.onstop=()=>{
   let a=document.createElement('a')
   a.href=URL.createObjectURL(new Blob(chunks,{type:'video/webm'}));a.download='Echo-'+clip.meta.script+'-'+mode+'.webm';a.click()
   setTimeout(()=>URL.revokeObjectURL(a.href),30000);stream.getTracks().forEach(t=>t.stop());$('record').textContent='● Record video'
 }
 at=0;play(true);$('record').textContent='Stop & save';recorder.start();composite()
}
draw(performance.now());requestAnimationFrame(loop)
document.title='Echo Studio · Ready'
/*PROBE*/

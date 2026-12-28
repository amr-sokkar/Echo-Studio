const $=s=>document.getElementById(s), V=(...x)=>new T.Vector3(...x), up=V(0,1,0)
const group=(parent,...pos)=>{const a=new T.Group();parent.add(a);if(pos.length)a.position.set(...pos);return a}
const mat=(c,opt={})=>new T.MeshStandardMaterial({color:c,roughness:.76,...opt})
const flat=c=>new T.MeshBasicMaterial({color:c})
const shared=new Map()
function material(c){
 if(c.isMaterial)return c
 if(!shared.has(c))shared.set(c,mat(c))
 return shared.get(c)
}
const cube=new T.BoxGeometry(), oval=new T.SphereGeometry(1,20,14)
function mesh(g,geo,m,x=0,y=0,z=0){
 const obj=new T.Mesh(geo,material(m));obj.position.set(x,y,z);g.add(obj);return obj
}
function box(g,m,x,y,z,w,h,d){let o=mesh(g,cube,m,x,y,z);o.scale.set(w,h,d);return o}
function ball(g,m,x,y,z,w,h=w,d=w){let o=mesh(g,oval,m,x,y,z);o.scale.set(w,h,d);return o}
function taper(g,m,x,y,z,a,b,h,n=16){
 return mesh(g,new T.CylinderGeometry(a,b,h,n),m,x,y,z)
}
function band(g,m,x,y,z,r,t){
 const o=mesh(g,new T.TorusGeometry(r,t,8,40),m,x,y,z);o.rotation.x=Math.PI/2;return o
}
function rod(g,m,p,q,r,b=r){
 const line=taper(g,m,0,0,0,b,r,1,12)
 aim(line,V(...p),V(...q));return line
}
function aim(o,a,b){
 const dir=b.clone().sub(a);o.position.lerpVectors(a,b,.5);o.scale.y=dir.length()
 if(o.scale.y>1e-5)o.quaternion.setFromUnitVectors(up,dir.normalize())
}
function canvasTexture(w,h,draw){
 const el=document.createElement('canvas');el.width=w;el.height=h
 draw(el.getContext('2d'),w,h)
 const t=new T.CanvasTexture(el);t.colorSpace=T.SRGBColorSpace;return t
}
const smudge=canvasTexture(128,128,c=>{
 const grad=c.createRadialGradient(64,64,1,64,64,64)
 grad.addColorStop(0,'#ffffffff');grad.addColorStop(.44,'#ffffff88');grad.addColorStop(1,'#ffffff00')
 c.fillStyle=grad;c.fillRect(0,0,128,128)
})
function shade(g,x,z,w,d,a=.55,c=0x161029){
 const o=mesh(g,new T.PlaneGeometry(w,d),new T.MeshBasicMaterial({color:c,transparent:true,opacity:a,map:smudge,depthWrite:false}),x,.012,z)
 o.rotation.x=-Math.PI/2;return o
}
const vec=p=>V(p[0],p[2]+1.53,-p[1])
function actor(world,ai){
 const root=group(world),suit=mat(0x143748,{metalness:.52,roughness:.32}),shell=mat(0x7be7e8,{metalness:.47,roughness:.29})
 const glow=flat(0x5affea),white=flat(0xdbffff),skin=0xffceb2,hair=0x251d35
 const jacket=ai?suit:0xe44828,collar=ai?shell:0xffae55,pants=ai?suit:0x22233c
 const trim=ai?glow:0xffedd5
 const chest=group(root),hips=group(root),head=group(root)
 // In this rig local +Z points toward the face.
 ball(hips,pants,0,0,0,.167,.128,.127)
 taper(hips,ai?shell:0x30304b,0,.06,0,.148,.16,.05).scale.z=.82
 box(hips,trim,0,.063,.127,.06,.03,.012)
 taper(chest,jacket,0,.052,0,.22,.147,.32).scale.z=.63
 ball(chest,jacket,0,.168,0,.222,.105,.137)
 taper(chest,pants,0,-.106,0,.151,.15,.075).scale.z=.78
 taper(chest,collar,0,.24,0,.093,.112,.072)
 band(chest,trim,0,.269,0,.092,.008)
 if(!ai){
   ball(chest,0xb82d23,0,.158,-.108,.196,.14,.095)
   box(chest,0xffdc99,0,.061,.132,.012,.337,.012)
   for(const x of [-.068,.068])rod(chest,trim,[x,.217,.1],[x,.093,.16],.005)
   box(chest,0x321f37,-.093,.153,.125,.062,.044,.013)
   box(chest,trim,-.093,.157,.134,.046,.008,.007)
 }else{
   for(let s of [-1,1]){
     const plate=ball(chest,shell,s*.10,.15,.081,.1,.091,.063);plate.rotation.z=s*.2
     rod(chest,glow,[0,.042,.146],[s*.134,.12,.133],.007)
     for(let k=0;k<3;k++)ball(chest,suit,s*.057,.024-k*.045,.093,.06,.04,.039)
   }
   ball(chest,white,0,.145,.15,.029,.029,.012)
 }
 ball(head,ai?shell:skin,0,0,.002,.119,.148,.118)
 if(ai){
   ball(head,suit,0,.01,.055,.122,.092,.089)
   ball(head,glow,0,.014,.137,.087,.012,.012)
   for(let s of [-1,1])ball(head,glow,s*.119,.01,0,.012,.043,.036)
 }else{
   ball(head,hair,0,.046,-.028,.145,.154,.143)
   ball(head,hair,0,.018,-.09,.14,.162,.103)
   for(let s of [-1,1]){
     ball(head,skin,s*.111,-.02,0,.02,.034,.02)
     ball(head,hair,s*.118,.021,.04,.026,.099,.046)
     let eye=group(head,s*.047,-.008,.111);eye.rotation.y=s*.37
     ball(eye,0xfff9ed,0,0,0,.031,.023,.007)
     ball(eye,0x2d1e35,0,0,.005,.017,.022,.006)
     ball(eye,flat(0xffffff),-.006,.008,.012,.005)
     ball(eye,hair,0,.02,.006,.035,.005,.003)
     ball(eye,hair,0,.041,-.002,.029,.004,.004)
     ball(eye,0xff9889,0,-.037,-.003,.024,.006,.003)
   }
   for(let i=-3;i<=3;i++){
     let x=i*.032
     let fringe=taper(head,i%2?hair:0x392844,x,.105,.104-Math.abs(x)*.36,.044,.002,.146+Math.abs(i)*.014,7)
     fringe.rotation.z=-.37+.07*i;fringe.rotation.x=-.28
   }
   ball(head,0x97483c,0,-.068,.106,.019,.004,.003)
   ball(head,0xe74826,0,.094,-.152,.066)
   for(let i=0;i<5;i++)rod(head,hair,[0,.118,-.165],[.055*i-.11,.236-.025*i,-.31-.02*i],.064,.008)
 }
 const parts=[]
 function limb(a,b,r1,r2,color,accent){
   const grp=group(root)
   taper(grp,color,0,0,0,r2,r1,1)
   if(accent)taper(grp,accent,0,.34,0,r2*1.15,r2*1.2,.105)
   if(ai){
      taper(grp,shell,0,-.07,0,r2*1.10,r1*1.06,.57)
      taper(grp,white,0,-.28,0,r1*1.06,r1*1.07,.026)
   }
   parts.push([a,b,grp])
 }
 limb(0,1,.127,.137,pants);limb(2,3,.069,.063,ai?suit:skin);limb(3,4,.06,.06,ai?suit:skin)
 const ends=[]
 for(let s of [0,1]){
   let a=5+s*3,k=11+s*3
   limb(2,a,.078,.076,jacket)
   limb(a,a+1,.079,.066,jacket,trim)
   limb(a+1,a+2,.072,.043,jacket,pants)
   limb(0,k,.089,.084,pants)
   limb(k,k+1,.09,.066,pants,ai?glow:null)
   limb(k+1,k+2,.069,.046,pants,collar)
   let boot=group(root),hand=group(root)
   ball(boot,ai?shell:0xf9ead9,0,-.034,.041,.061,.064,.117)
   ball(boot,pants,0,-.073,.043,.064,.03,.122)
   box(boot,collar,0,-.01,.106,.102,.035,.055)
   ball(hand,ai?shell:skin,0,-.029,0,.039,.069,.034)
   ball(hand,ai?suit:skin,.03,-.013,.015,.019,.036,.019)
   ends.push([boot,hand,k,a])
 }
 const joints=Array.from({length:17},(_,i)=>{
   let r=[5,8].includes(i)?.079:[6,9,12,15].includes(i)?.064:0
   return r?ball(root,ai?suit:i<11?jacket:pants,0,0,0,r):null
 })
 const pins=ai?Array.from({length:17},()=>ball(root,glow.clone(),0,0,0,.024)):null
 const shadows=[0,2,13,16].map(()=>shade(world,0,0,1,1,.49,ai?0x017979:0x342040))
 function orient(o,x,y){
   let z=y.clone().cross(x).normalize();x=y.clone().cross(z).normalize()
   o.quaternion.setFromRotationMatrix(new T.Matrix4().makeBasis(x,y,z))
 }
 function update(j,truth,errors){
   const p=j.map(vec),right=p[8].clone().sub(p[5]).normalize(),axis=p[3].clone().sub(p[1]).normalize()
   chest.position.copy(p[1]);orient(chest,right,axis)
   hips.position.copy(p[0]);orient(hips,p[14].clone().sub(p[11]),p[1].clone().sub(p[0]).normalize())
   head.position.copy(p[4]);orient(head,right,p[4].clone().sub(p[3]).normalize())
   parts.forEach(([a,b,o])=>aim(o,p[a],p[b]))
   for(let [boot,hand,k,a] of ends){
     boot.position.copy(p[k+2]);orient(boot,right,p[k+1].clone().sub(p[k+2]).normalize())
     hand.position.copy(p[a+2]);orient(hand,right,p[a+1].clone().sub(p[a+2]).normalize())
   }
   joints.forEach((o,i)=>o?.position.copy(p[i]))
   if(ai)pins.forEach((o,i)=>{
     o.visible=errors;o.position.copy(p[i]);o.material.depthTest=false;o.renderOrder=9
     o.material.color.set(0x65ffe5).lerp(new T.Color(0xff4357),Math.min(1,p[i].distanceTo(vec(truth[i]))/.4))
   })
   shadows.forEach((o,i)=>{let a=p[[0,2,13,16][i]];o.position.set(a.x,.015,a.z);o.scale.set(i<2?1.16:.56,i<2?.98:.62,1);o.material.opacity=.56/(1+Math.max(0,a.y)*1.9)})
 }
 return {root,update}
}

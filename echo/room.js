function lightStage(sc,ai){
 sc.add(new T.HemisphereLight(ai?0xc0eeff:0xfff7ef,ai?0x255179:0xffc9b5,ai?1.34:1.74))
 let sun=new T.DirectionalLight(ai?0x9afaff:0xffe8c0,ai?2.85:2.38);sun.position.set(-4,6,4);sc.add(sun)
 let rim=new T.DirectionalLight(ai?0x00ecc9:0xffbc74,3.2);rim.position.set(3,2,-3);sc.add(rim)
}
function loft(sc){
 let random=134
 const rand=()=>((random=random*16807%2147483647)/2147483647)
 sc.background=new T.Color(0xffdfbb)
 const mural=canvasTexture(1800,700,(c,w,h)=>{
  let sky=c.createLinearGradient(0,0,0,h);sky.addColorStop(0,'#80b6d4');sky.addColorStop(.55,'#ffceae');sky.addColorStop(.82,'#ffdfa0');c.fillStyle=sky;c.fillRect(0,0,w,h)
  c.fillStyle='#fff9d4';c.beginPath();c.arc(570,292,54,0,7);c.fill()
  for(let i=0;i<48;i++){
   c.fillStyle='#fff1e478';c.beginPath();c.ellipse(rand()*w,rand()*300,rand()*200,rand()*12,0,0,7);c.fill()
  }
  for(let k=0;k<3;k++)for(let x=0;x<w;){
   const b=24+rand()*66,y=300+90*k+rand()*155
   c.fillStyle=['#bb9eaa','#937e98','#645774'][k];c.fillRect(x,y,b,700)
   c.fillRect(x+b*.32,y-15,b*.4,18);c.fillRect(x+b*.48,y-36,2,30)
   for(let i=x+5;i<x+b-5;i+=11)for(let j=y+8;j<690;j+=16){
     c.fillStyle=rand()>.76?'#ffdfa4':'#ffffff26';c.fillRect(i,j,6,8)
   }
   x+=b+rand()*4
  }
 })
 const muralMat=new T.MeshBasicMaterial({map:mural,side:T.DoubleSide})
 mesh(sc,new T.PlaneGeometry(13,6.2),muralMat,0,1.88,-9)
 const plank=canvasTexture(1024,1024,(c,w,h)=>{
   c.fillStyle='#68483b';c.fillRect(0,0,w,h)
   for(let i=0;i<32;i++)for(let j=-1;j<5;j++){
     let x=i*32,z=j*236+(i%3)*77
     c.fillStyle=['#be8b62','#c88e65','#ce9972','#c79267'][Math.floor(rand()*4)]
     c.fillRect(x,z,31.5,235)
     for(let k=0;k<36;k++){c.fillStyle='#60301313';c.fillRect(x+rand()*31,z+rand()*162,rand()*2,rand()*73)}
   }
 })
 const floor=mesh(sc,new T.PlaneGeometry(6.8,9.3),mat(0xffffff,{map:plank}),0,0,-4.2);floor.rotation.x=-Math.PI/2
 const oak=0xb37449,frame=0x423948
 box(sc,0xead4b5,-3.23,1.65,-4,.13,3.4,8.45)
 box(sc,0xceac90,3.23,1.65,-4,.13,3.4,8.45)
 for(let x of [-3.12,-2.14,-1.04,0,1.04,2.14,3.12])box(sc,frame,x,1.68,-7.99,.065,3.55,.09)
 for(let y of [.42,2.73,3.21])box(sc,frame,0,y,-7.99,6.44,.07,.09)
 box(sc,0xd5baa6,0,.19,-8,6.45,.42,.1)
 box(sc,oak,0,.405,-7.94,6.5,.058,.19)
 for(let i=0;i<13;i++)box(sc,0xa47459,3.11,1.5,-7.8+i*.112,.08,3.1,.053)
 // Sunlight and long cast bars on the timber floor.
 const sun=new T.MeshBasicMaterial({color:0xffe2a7,transparent:true,opacity:.33,depthWrite:false})
 for(let k=0;k<5;k++){
   const a=-2.6+k*1.04,b=a+.97
   const geo=new T.BufferGeometry()
   geo.setAttribute('position',new T.Float32BufferAttribute([a,.007,-7.9,b,.007,-7.9,b+1.6,.007,-2.5,a+1.6,.007,-2.5],3))
   geo.setIndex([2,1,0,0,3,2]);geo.computeVertexNormals();sc.add(new T.Mesh(geo,sun))
 }
 // Upholstered sofa, low bookcase, ceramic pots and pendant lamps.
 function plant(x,z,h){
   const g=group(sc,x,0,z);g.scale.setScalar(h)
   shade(g,0,0,1,.8);taper(g,0xe9b989,0,.21,0,.225,.166,.42)
   for(let j=0;j<19;j++){
     let a=j*2.4,len=.56+rand()*.79
     let p=[Math.cos(a)*.33,.33+len,Math.sin(a)*.33]
     rod(g,0x486a4f,[0,.3,0],p,.013)
     const leaf=ball(g,j%2?0x2c6d55:0x729046,...p,.103,.29,.045)
     leaf.rotation.order='YXZ';leaf.rotation.y=Math.PI/2-a;leaf.rotation.x=1
   }
 }
 plant(-2.61,-7.1,1.42);plant(2.5,-6.87,1.12);plant(2.7,-1.6,.79)
 box(sc,0x38686a,-.58,.29,-7.05,2.9,.45,.83)
 box(sc,0x3f777b,-.58,.67,-7.41,2.95,.7,.21)
 for(let i=0;i<3;i++)box(sc,0x589295,-1.51+i*.94,.531,-7.01,.91,.14,.69)
 for(let i of [-2.02,.86])box(sc,0x376465,i,.48,-7.08,.19,.57,.92)
 for(let i of [-1.6,.45]){const a=box(sc,i<0?0xf7b259:0xeccfb3,i,.78,-7.15,.42,.42,.12);a.rotation.z=i*.23}
 shade(sc,-.56,-7,4,1.7)
 const shelf=group(sc,-2.91,0,-4.84)
 for(let j=0;j<4;j++)box(shelf,oak,0,.1+j*.4,0,.45,.056,2.46)
 for(let z of [-1.2,1.2])box(shelf,frame,0,.68,z,.41,1.33,.04)
 for(let j=0;j<3;j++)for(let k=0;k<17;k++){
   let h=.17+rand()*.16
   box(shelf,[0x364860,0xe6af7b,0xc46149,0x347470,0xdbceb0][k%5],0,.13+j*.4+h/2,-1.06+k*.13,.27,h,.1)
 }
 for(let x of [1.21,1.89]){
   rod(sc,frame,[x,3.8,-6.8],[x,2.37,-6.8],.01)
   taper(sc,frame,x,2.36,-6.8,.05,.243,.18)
   ball(sc,flat(0xffedb1),x,2.255,-6.8,.109,.058,.109)
 }
 box(sc,0x764336,2.76,.394,-4.6,.58,.78,2.45)
 box(sc,0x9a6745,2.74,.807,-4.6,.67,.052,2.54)
 for(let i=0;i<4;i++){
    box(sc,0xc58659,2.445,.43,-5.5+.6*i,.05,.658,.575)
    box(sc,frame,2.406,.61,-5.5+.6*i,.024,.033,.23)
 }
 for(let i=0;i<6;i++)box(sc,[0x443957,0xb46142,0x41847c][i%3],2.7,.953,-4.9+i*.073,.31,.25,.064)
 taper(sc,0x446573,2.67,1,-5.46,.12,.17,.34)
 for(let i=-2;i<=2;i++)rod(sc,0x354659,[2.67,1.12,-5.46],[2.69+i*.076,1.61-Math.abs(i)*.1,-5.46+.095*i],.007)
 const radar=group(sc,0,1.53,0)
 box(radar,0x1d2334,0,0,0,.35,.23,.1)
 box(radar,0x465a68,0,0,-.06,.3,.176,.02)
 for(let i=0;i<4;i++)for(let k=0;k<3;k++)box(radar,flat(0x73ffff),-.09+.06*i,-.049+.05*k,-.08,.028,.024,.012)
 rod(radar,frame,[0,0,0],[0,-1.5,0],.024)
 for(let x of [-.26,.26])rod(radar,frame,[0,-1.1,0],[x,-1.53,-.14],.016)
 const support=group(sc),chair=group(support),bed=group(support)
 for(let s of [-1,1])for(let t of [-1,1])box(chair,frame,s*.209,.218,t*.211,.048,.44,.048)
 box(chair,0x3b6876,0,.436,0,.55,.096,.54)
 box(chair,0x365f68,0,.74,.257,.553,.56,.07)
 box(bed,oak,0,.21,0,1.12,.34,2.3);box(bed,0xf4dfcc,0,.419,0,1.14,.145,2.31)
 box(bed,0x83adac,0,.506,-.56,1.15,.036,1.15)
 return function(meta){
    support.position.set(meta.center[0],0,-meta.center[1]);support.rotation.y=meta.yaw
    chair.visible=meta.script==='sit';bed.visible=meta.script==='recline'
 }
}
function lab(sc){
 sc.background=new T.Color(0x071620)
 sc.fog=new T.FogExp2(0x071620,.095)
 const grid=new T.GridHelper(26,65,0x277580,0x164053);grid.position.z=-4;sc.add(grid)
 const ring=group(sc)
 for(let [r,w] of [[.77,.006],[.815,.002],[1.03,.003]])band(ring,flat(0x208e95),0,.009,0,r,w)
 for(let i=0;i<48;i++){
   let a=i*Math.PI/24
   box(ring,flat(i%4?0x187278:0x61eddb),.9*Math.cos(a),.009,.9*Math.sin(a),i%4?.036:.09,.003,.009).rotation.y=-a
 }
 for(let i=0;i<12;i++)rod(sc,flat(0x174158),[-6+i,0,-9],[-6+i,4,-9],.004)
 return ring
}

import base64,webbrowser,sys
from .learn import *

def clips(loops=M):
    clips=[]
    for seed,kind in [(680001,'fall'),(680015,'walk'),(680002,'sit'),(680003,'bend'),
                      (680004,'kneel'),(680005,'turn'),(680006,'recline'),(400017,'fast'),(400018,'fall')]:
        if seed<500000:
            from radarsim.demo_motion import scene
            y,labels,old=scene(seed,kind)
            y-=RADAR
            l=[{0:1,1:4,3:2,-1:3}[int(i)] for i in labels]
            m=dict(seed=seed,script='sit' if kind=='fast' else 'fall',center=old['position'],
                   height=old['height'],yaw=old['yaw'],onset=old['start'],end=old['end'],
                   stress='Stress · Fast sit' if kind=='fast' else 'Stress · Fall')
            x,heat=render(y,seed,True,loops)
        else:
            x,y,l,m,heat=generate((seed,kind,False),True,loops)
        assert x[...,5].sum(-1).min()>0
        rows=[]
        for f,t,label,h in zip(x,y,l,heat):
            power=np.clip(255+50*np.log10(np.maximum(h/h.max(),1e-8)),0,255).astype('u1')
            rows.append(dict(p=xyz(f[f[:,5]>0]).round(5).tolist(),truth=t.round(5).tolist(),
                actual=int(label),map=base64.b64encode(power.tobytes()).decode()))
        for mode in MODES:
            p,q=infer(x[None],mode)
            if seed<500000 and loops==M:
                with np.load(ROOT/'stress.npz') as saved:
                    np.testing.assert_allclose(saved[f'base{seed}_{mode}42'],p[0],atol=1e-5)
                    np.testing.assert_allclose(saved[f'base{seed}_{mode}42_prob'],q[0],atol=1e-5)
            for i,r in enumerate(rows):
                r[mode]=dict(j=p[0,i].astype(float).round(5).tolist(),prob=q[0,i].astype(float).round(6).tolist())
            hits=events(q[0],x[...,5].sum(-1)>0)
            m[mode]=int(hits[0]) if len(hits) else -1
        clips.append(dict(meta=m,frames=rows))
        print(seed,kind,m['full'],flush=True)
    return clips

def build(fresh):
    WORK.mkdir(exist_ok=True,parents=True)
    path=WORK/'showcase.json'
    if fresh or not path.exists():
        path.write_text(json.dumps(dict(clips=clips(),short=clips(24),labels=LABELS,dr=DR,dv=DV),separators=(',',':'),allow_nan=False))
    html=Path('echo/app.html').read_text('utf8')
    lib=Path('echo/vendor/build/three.module.min.js').read_bytes()
    module='import * as T from "data:text/javascript;base64,'+base64.b64encode(lib).decode()+'";\n'
    for name in ['art','room','studio']:module+=Path('echo/'+name+'.js').read_text('utf8')+'\n'
    content=html.replace('/*STUDIO*/',module).replace('/*CLIPS*/',path.read_text()).replace('/*LICENSE*/',Path('echo/vendor/LICENSE').read_text())
    target=ROOT/'Echo-Studio.html'
    target.write_text(content,'utf8')
    print(target)
    if '--open' in sys.argv:webbrowser.open(target.resolve().as_uri())
if __name__=='__main__':build('--reuse' not in sys.argv)

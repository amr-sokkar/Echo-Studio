from .learn import *
from radarsim.demo_motion import scene

def run():
    old=json.loads(Path('reports/V4/registry.json').read_text())
    specs=[s for s in old if 400000<=s['seed']<=400019]
    assert len(specs)==20 and sum(s['kind']=='fall' for s in specs)==10
    for split,base in [('train',610000),('dev',620000),('held',630000)]:
        raw,_,_=readset(split)
        assert np.array_equal(generate((base,'walk',split=='held'))[0],raw[0])
    metrics={}
    values={}
    for s in specs:
        j,_,m=scene(s['seed'],s['kind'])
        j-=RADAR
        for shifted in [False,True]:
            raw,_=render(j,s['seed'],perturb=shifted)
            k=('shift' if shifted else 'base')+str(m['seed'])
            values[k+'_x']=raw
            values[k+'_y']=j
            seen=raw[...,5].sum(-1)>0
            assert seen.all()
            for mode in MODES:
                for seed in SEEDS:
                    p,q=infer(raw[None],mode,seed)
                    key=mode+str(seed)
                    values[k+'_'+key]=p[0]
                    values[k+'_'+key+'_prob']=q[0]
                    cm=float(np.linalg.norm(p[0]-j,axis=-1).mean()*100)
                    idx=events(q[0],seen)
                    t=float(idx[0]*DT) if len(idx) else None
                    if m['kind']=='fall':
                        outcome='miss' if t is None else 'early' if t<m['start'] else 'late' if t>m['end']+1 else 'hit'
                    else:outcome='quiet' if t is None else 'false'
                    metrics.setdefault(key,[[],[]])[int(shifted)].append(dict(scene=m['seed'],script=m['kind'],cm=cm,event=outcome,trigger=t))
    for key,runs in metrics.items():
        print(key,[(round(np.mean([s['cm'] for s in r]).item(),3),*[sum(s['event']==a for s in r) for a in ['hit','false','early','late']]) for r in runs])
    (ROOT/'stress.json').write_text(json.dumps(metrics,indent=1))
    np.savez_compressed(ROOT/'stress.npz',**values)
if __name__=='__main__':run()

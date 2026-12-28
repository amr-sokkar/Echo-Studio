"""Calculate scene-paired estimates from untouched simulation seeds."""
from .learn import *
import csv
def metric(pred,true,prob,label,meta,seen):
    cm=np.linalg.norm(pred-true,axis=-1)*100
    per=cm.mean((1,2))
    stats=dict(mean=float(per.mean()),by_scene=per.tolist(),
               joint=dict(zip(JOINT_NAMES,cm.mean((0,1)).tolist())),
               script={k:float(per[[m['script']==k for m in meta]].mean()) for k in SCRIPTS})
    if prob is None:return stats
    matrix=np.zeros((len(LABELS),)*2,int)
    np.add.at(matrix,(label.ravel(),prob.argmax(-1).ravel()),1)
    f1=2*matrix.diagonal()/(matrix.sum(1)+matrix.sum(0)).clip(1)
    ev=[]
    for p,m,o in zip(prob,meta,seen):
        i=events(p,o)
        t=float(i[0]*DT) if len(i) else None
        result='quiet'
        if m['script']=='fall':
            result='miss' if t is None else 'early' if t<m['onset'] else 'late' if t>m['end']+1 else 'hit'
        elif t is not None: result='false'
        ev.append(dict(seed=m['seed'],result=result,time=t))
    stats.update(f1=float(f1.mean()),class_f1=dict(zip(LABELS,f1.tolist())),matrix=matrix.tolist(),events=ev,
                 counts={t:sum(v['result']==t for v in ev) for t in ['hit','miss','early','late','false','quiet']})
    return stats

def run():
    x,y,l=readset('held')
    meta=json.loads((ROOT/'held.json').read_text())
    seen=x[...,5].sum(-1)>0
    assert seen.all()
    print('held',len(x),int(seen.sum()),'density',float(x[...,5].sum(-1).mean()))
    tpl=np.array(list(evaluate_joints(PoseState(0,0,0,.93),height_m=1.75,body_scale=1).values()))
    baseline=inputs(x,'full')[1].numpy()[:,:,None]+(tpl-tpl.mean(0))
    results={'centroid':metric(baseline,y,None,l,meta,seen)}
    print('centroid',results['centroid']['mean'])
    preds=dict(truth=y,labels=l,detections=x,centroid=baseline)
    for mode in MODES:
        for seed in SEEDS:
            key=mode+str(seed)
            p,q=infer(x,mode,seed)
            preds[key]=p
            preds[key+'_prob']=q
            s=results[key]=metric(p,y,q,l,meta,seen)
            print(key,round(s['mean'],3),round(s['f1'],4),s['counts'],flush=True)
    np.savez_compressed(ROOT/'predictions.npz',**preds)
    avg=lambda m,k:np.mean([results[m+str(s)][k] for s in SEEDS],axis=0)
    delta=avg('horizontal','by_scene')-avg('full','by_scene')
    boot=np.random.default_rng(156).choice(delta,(5000,len(delta))).mean(1)
    summary={m:dict(cm=float(avg(m,'mean')),macro_f1=float(avg(m,'f1'))) for m in MODES}
    summary.update(delta_cm=float(delta.mean()),interval=np.percentile(boot,[2.5,97.5]).tolist(),
                   wins=int((delta>0).sum()),held=len(meta),frames=int(seen.size))
    print(summary)
    (ROOT/'metrics.json').write_text(json.dumps(dict(summary=summary,results=results),indent=1,allow_nan=False))
    with (ROOT/'paired.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['scene','script','height_m',*MODES,'delta_cm'])
        for i,m in enumerate(meta):writer.writerow([m['seed'],m['script'],m['height'],*[avg(k,'by_scene')[i] for k in MODES],delta[i]])
if __name__=='__main__':run()

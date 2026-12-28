"""Jointly estimate pose and activity from detector outputs alone."""
from .scenes import *
import torch
from torch import nn
import json,time
torch.set_num_threads(1)
SEEDS=(42,43,44)
MODES=('full','horizontal','frame')
def inputs(raw,mode):
    a=raw.copy()
    if mode=='horizontal':a[...,2]=0
    p=xyz(a)
    n=a[...,5:].sum(-2).clip(min=1)
    center=p.sum(-2)/n
    # Subtract only this frame's detection centroid.
    f=np.concatenate((p-center[...,None,:],a[...,3:5],a[...,5:]),axis=-1)
    return [torch.from_numpy(v.astype('f')) for v in (f,center)]

class Tracker(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        self.enc=nn.Sequential(nn.Linear(5,48),nn.SiLU(),nn.Linear(48,48),nn.SiLU())
        self.embed=nn.Sequential(nn.Linear(100,128),nn.LayerNorm(128),nn.SiLU())
        self.gru=nn.GRU(128,128,batch_first=True) if mode!='frame' else None
        self.out=nn.Sequential(nn.Linear(128,128),nn.SiLU(),nn.Linear(128,51))
        self.act=nn.Linear(128,len(LABELS))
    def forward(self,f,c):
        mask=f[...,5:]
        num=mask.sum(-2)
        h=self.enc(f[...,:5])
        mx=h.masked_fill(mask==0,-100).amax(-2)
        z=self.embed(torch.cat([(h*mask).sum(-2)/num.clamp(min=1),mx,c,num/10],-1))
        if self.gru is not None:z=self.gru(z)[0]
        return self.out(z).reshape(*z.shape[:-1],17,3)+c.unsqueeze(-2),self.act(z)

def readset(key):
    with np.load(WORK/(key+'.npz')) as a:return a['x'],a['y'],a['l']

def length(p):return (p[:,:,1:]-p[:,:,PARENTS]).norm(dim=-1)
def train(job):
    mode,seed=job
    start=time.process_time()
    torch.manual_seed(seed)
    raw,y,l=readset('train')
    y=torch.from_numpy(y);l=torch.from_numpy(l).long()
    f,c=inputs(raw,mode)
    net=Tracker(mode)
    optimizer=torch.optim.AdamW(net.parameters(),lr=.003)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,36,eta_min=.00025)
    weights=torch.bincount(l.flatten()).float().rsqrt()
    history=[]
    for epoch in range(36):
        losses=[]
        for i in torch.randperm(len(y)).split(20):
            p,q=net(f[i],c[i])
            err=(p-y[i]).norm(dim=-1).mean()
            bone=(length(p)-length(y[i])).abs().mean()
            flow=(p.diff(dim=1)-y[i].diff(dim=1)).abs().mean()
            ce=nn.functional.cross_entropy(q.transpose(1,2),l[i],weight=weights)
            loss=err+.18*bone+.12*flow+.065*ce
            optimizer.zero_grad();loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),2.)
            optimizer.step()
            losses.append([err.item(),ce.item()])
        schedule.step()
        history.append(np.mean(losses,0).tolist())
    key=mode+str(seed)
    torch.save(net.state_dict(),ROOT/(key+'.pt'))
    (ROOT/(key+'.json')).write_text(json.dumps(dict(loss=history,cpu_s=time.process_time()-start)))
    print(key,'train final',history[-1],flush=True)

@torch.inference_mode()
def infer(x,mode='full',seed=42):
    net=Tracker(mode)
    net.load_state_dict(torch.load(ROOT/(mode+str(seed)+'.pt'),weights_only=True,map_location='cpu'))
    net.eval()
    p,q=net(*inputs(x,mode))
    return p.numpy(),q.softmax(-1).numpy()

def events(prob,observed):
    fall=(prob.argmax(-1)==2)&(prob[...,2]>=.6)&observed
    return np.flatnonzero(fall[1:]&fall[:-1])+1

if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(train,[(m,s) for s in SEEDS for m in MODES]))

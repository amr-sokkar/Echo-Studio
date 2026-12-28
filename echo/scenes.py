import sys
from pathlib import Path
import numpy as np
from .signal import *
sys.path.insert(0,str(Path('external/sim_work/src').resolve()))
from radarsim.demo_motion import PoseState,evaluate_joints
from radarsim.demo_sensor import PARENTS, JOINT_NAMES
SCRIPTS=['walk','fall','sit','bend','kneel','turn','recline']
LABELS=['Standing','Walking','Falling','On floor','Sitting','Bending','Kneeling','Turning','Reclining']
FRAMES=112
ROOT=Path('reports/Echo')
WORK=Path('scratch/echo')

def motion(seed,kind,held=False):
    rng=np.random.default_rng(seed)
    h=(1.55 if seed%2 else 1.95) if held else rng.uniform(1.61,1.89)
    build=rng.uniform(.88,1.12)
    yaw=rng.choice([-1,1])*rng.uniform(.58,2.58)
    direction=np.array([-np.sin(yaw),np.cos(yaw)])
    center=np.array([rng.uniform(-.45,.45),rng.uniform(3.1,5.05)])
    speed=rng.uniform(.66,1.04)
    start=rng.uniform(1.55,3.10)
    duration=rng.uniform(*dict(walk=(1,2),fall=(.54,.98),sit=(.86,1.6),bend=(1.3,2.1),
                kneel=(1.1,1.75),turn=(1.15,2.15),recline=(1.3,2.35))[kind])
    phase=rng.uniform(0,6.28)
    ang=rng.choice([-1,1])*rng.uniform(1.4,2.85)
    dt=DT*np.arange(FRAMES)
    joints=[];labels=[]
    for t in dt:
        u=np.clip((t-start)/duration,0,1)
        q=u*u*(3-2*u)
        bend=np.sin(u*np.pi)**2 if kind=='bend' else 0.
        fall=q if kind=='fall' else 0.
        lie=q if kind=='recline' else 0.
        kneel=q if kind=='kneel' else 0.
        seated=q if kind=='sit' else 1-lie if kind=='recline' else 0.
        turn=q if kind=='turn' else 0.
        gait=np.clip((start-t)/.45,0,1) if kind in ['sit','fall'] else 0
        dist=-min(1.48,max(0,start-t)*speed) if gait else 0.
        if kind=='walk':
            dist=1.62*np.sin((t-3)*speed/1.62)
            gait=np.cos((t-3)*speed/1.62)
        if kind in ['sit','fall'] and (start-t)*speed>1.48:gait=0.
        swing=.46*gait*np.sin(2*np.pi*dist/(.69*h)+phase)
        step=.17*abs(gait)
        xy=center+direction*(dist+.45*fall+.25*(1-seated) * (kind=='sit'))
        lean=1.25*bend+.08*seated+.012*np.sin(3*t+phase)
        tilt=np.pi/2*(fall-lie)
        z=(.53-.04*abs(swing))*h-.185*bend
        z+=(.56-z)*seated
        z+=(.26*h-z)*kneel
        if fall:z=.145+(z-.145)*np.cos(tilt)
        if kind=='recline':z=.56+.028*q
        hip=1.55*seated+.55*bend
        knee=1.54*seated+.98*bend+1.55*kneel
        arm=.45*bend+.46*seated+.48*np.sin(np.pi*fall)+.17*kneel
        state=PoseState(*xy,yaw+turn*ang,z,pelvis_pitch_rad=tilt,torso_pitch_rad=lean,leg_follow_pelvis=1,
            left_hip_pitch_rad=hip+swing,right_hip_pitch_rad=hip-swing,
            left_knee_pitch_rad=knee+step+max(-swing,0),right_knee_pitch_rad=knee+step+max(swing,0),
            left_shoulder_pitch_rad=arm-swing,right_shoulder_pitch_rad=arm+swing,
            left_shoulder_abduction_rad=.11,right_shoulder_abduction_rad=.11,
            left_elbow_pitch_rad=.14,right_elbow_pitch_rad=.14)
        joints.append(list(evaluate_joints(state,height_m=h,body_scale=build).values()))
        lab=1 if abs(gait)>.03 else 0
        if kind=='recline':lab=4 if t<start else 8
        if t>=start and kind!='walk':
            lab=dict(fall=2 if u<1 else 3,sit=4,bend=5 if u<1 else 0,
                     kneel=6,turn=7 if u<1 else 0,recline=8)[kind]
        labels.append(lab)
    meta=dict(seed=seed,script=kind,height=h,yaw=float(yaw),center=center.tolist(),onset=start,end=start+duration)
    return np.array(joints)-RADAR,np.array(labels),meta

def generate(arg,show=False,loops=M):
    seed,kind,held=arg
    j,labels,meta=motion(seed,kind,held)
    x,heat=render(j,seed,show,loops)
    return x,j.astype('f'),labels,meta,heat

def render(j,seed,show=False,loops=M,perturb=False):
    rng=np.random.default_rng(seed+1500000)
    pts=np.concatenate((j,.5*(j[:,PARENTS]+j[:,1:])),axis=1)
    if perturb:
        offsets=np.random.default_rng(seed+3100000)
        a,b=j[:,PARENTS],j[:,1:]
        pts[:,1:17]=b+(a-b)*offsets.uniform(.1,.4,(16,1))
        pts[:,17:]=a+(b-a)*offsets.uniform(.15,.85,(16,1))
    vel=np.diff(pts,axis=0,prepend=pts[:1])/DT
    amp=np.array([1.3,1.3,1.4,.68,1,.78,.5,.42,.78,.5,.42,.7,.55,.38,.7,.55,.38]+[.55]*16)
    amp*=rng.uniform(.78,1.2,len(amp))
    phase=rng.uniform(0,2*np.pi,len(amp))
    x=[];heat=[]
    for p,v in zip(pts,vel):
        iq=echo(p,v,amp,phase,rng)
        feat,e=receive(iq[:,:loops])
        x.append(feat)
        if show:heat.append(e)
    return np.array(x),heat

def dataset():
    from concurrent.futures import ProcessPoolExecutor
    import time,json
    WORK.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    with ProcessPoolExecutor(max_workers=5) as pool:
        for key,base,n in [('train',610000,280),('dev',620000,35),('held',630000,70)]:
            jobs=[(base+i,SCRIPTS[i%7],key=='held') for i in range(n)]
            results=list(pool.map(generate,jobs,chunksize=2))
            x,y,l,m,_=zip(*results)
            np.savez(WORK/(key+'.npz'),x=x,y=y,l=l)
            (ROOT/(key+'.json')).write_text(json.dumps(m,indent=1))
            print(key,n,np.array(x).shape,round(time.monotonic()-start,2),flush=True)
if __name__=='__main__':dataset()

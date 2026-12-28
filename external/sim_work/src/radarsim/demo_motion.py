"""Parametric demonstrations on the existing 17-joint rig. World Z up."""
import numpy as np
from radarsim.motion.kinematics import PoseState, evaluate_joints
from radarsim.demo_sensor import DT

def scene(seed,kind):
    r=np.random.default_rng(seed)
    h=r.uniform(1.53,1.91)
    scale=r.uniform(.87,1.15)
    width,depth=r.uniform(4.5,6.5),r.uniform(7,9)
    x,y=r.uniform(-.93,.93),r.uniform(2.6,4.95)
    yaw=r.uniform(-np.pi,np.pi)
    direction=np.array([-np.sin(yaw),np.cos(yaw)])
    speed=r.uniform(.62,1.23)
    start=r.uniform(2.15,3.45)
    duration={'walk':2,'sit':r.uniform(.95,1.55),'fast':r.uniform(.45,.78),
              'lie':r.uniform(1.8,3.1),'fall':r.uniform(.49,1.04),
              'bend':r.uniform(.85,1.55),'rise':r.uniform(.85,1.35)}[kind]
    end=start+duration
    length=end+r.uniform(2.7,4.1)
    if kind=='walk':length=r.uniform(6,9)
    if kind=='lie':length+=1.5
    times=np.arange(0,length,DT)
    seated=kind in ('lie','rise')
    chair=kind in ('sit','fast','rise')
    bed=kind=='lie'
    furniture=[['table',width/2-.46,r.uniform(1.8,depth-1),.7,1.2,.72,0]]
    if chair or bed:
        furniture.append(['bed' if bed else 'seat',x,y,1.25 if bed else .6,
                          2.2 if bed else .55,.45,yaw])
    if kind=='bend':
        furniture.append(['object',x+direction[0]*.55,y+direction[1]*.55,.13,.13,.15,0])
    phase=r.uniform(0,6.28)
    period=r.uniform(.87,1.24)
    def pose(t):
        u=np.clip((t-start)/duration,0,1)
        q=u*u*(3-2*u)
        s=q if chair else 0.
        if kind=='rise':s=1-q
        if bed:s=1-q
        tilt=q*np.pi/2 if kind=='fall' else -q*np.pi/2 if bed else 0.
        bend=1.16*np.sin(np.pi*u)**2 if kind=='bend' else 0.
        stride=np.sin(t*2*np.pi/period+phase)
        gait=0 if seated else np.clip((start-t)/.42,0,1)
        xy=np.array([x,y])
        if kind=='walk':
            gait=1
            xy+=direction*1.3*np.sin((t-length/2)*speed/1.3)
        elif not seated:
            xy-=direction*min(1.19,speed*max(0,start-t))
        if kind=='fall':xy+=direction*.31*q
        if chair:xy+=direction*.29*(1-s)
        swing=.41*stride*gait
        z=.53*h+gait*.028*np.cos(4*np.pi*t/period)-.17*bend
        z=z*(1-s)+.555*s
        if kind=='fall':z=.145+(z-.145)*np.cos(tilt)
        if bed:z=.555+.035*q
        arm=.4*bend+.35*s
        state=PoseState(*xy,yaw,z,pelvis_pitch_rad=tilt,leg_follow_pelvis=1,
            torso_pitch_rad=bend+.11*s+.011*np.sin(1.6*t+phase),
            left_hip_pitch_rad=s*1.55+swing+.55*bend,right_hip_pitch_rad=s*1.55-swing+.55*bend,
            left_knee_pitch_rad=1.54*s+.22*gait+max(0,-swing)+.95*bend,
            right_knee_pitch_rad=1.54*s+.22*gait+max(0,swing)+.95*bend,
            left_shoulder_pitch_rad=arm-swing,right_shoulder_pitch_rad=arm+swing)
        return list(evaluate_joints(state,height_m=h,body_scale=scale).values())
    # Keyframe interpolation preserves output cadence while reducing rig evaluations.
    ix=np.unique(np.r_[np.arange(0,len(times),3),len(times)-1])
    key=np.array([pose(times[j]) for j in ix]).reshape(len(ix),-1)
    joints=np.stack([np.interp(times,times[ix],col) for col in key.T],axis=1).reshape(-1,17,3)
    labels=np.zeros(len(times),int)
    if chair:labels[:]=np.where(times<start,0,1) if kind!='rise' else np.where(times<=end,1,0)
    if bed:labels[:]=np.where(times<start,1,2)
    if kind=='fall':labels[:]=np.where(times<start,0,np.where(times<end,3,-1))
    meta=dict(seed=seed,kind=kind,height=h,scale=scale,room=[width,depth],furniture=furniture,
              yaw=yaw,speed=speed,period=period,position=[x,y],start=start,end=end,frames=len(times))
    return joints,labels,meta

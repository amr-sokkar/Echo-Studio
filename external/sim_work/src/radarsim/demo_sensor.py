"""V4 synthetic sensor. No RF, tracking, body labels or scenario IDs.
Empirical statistics use mm-ADL (Zenodo 22405011). See V4 data_contract.md.
"""
import numpy as np
from radarsim.motion.types import JOINT_NAMES, JOINT_PARENTS

PARENTS = np.array([JOINT_NAMES.index(JOINT_PARENTS[k]) for k in JOINT_NAMES[1:]])
DT = .055
RADAR = np.array([0.,0.,1.53])

def simulate(world, config, seed):
    """Sample torso-weighted tapered limb proxies under an empirical burst model."""
    rig = np.asarray(world) - RADAR
    n = len(rig)
    rng = np.random.default_rng(seed)
    velocity = np.gradient(rig, DT, axis=0)
    vr = (velocity*rig).sum(2)/np.linalg.norm(rig,axis=2).clip(.1)
    speed = np.median(abs(vr),axis=1)
    distance = np.linalg.norm(rig.mean(1),axis=1)
    s = config['assumptions']
    moving = speed + rng.exponential(s['motion_jitter'],n) >= s['motion_cut']
    cells = (distance>=s['range_cut']).astype(int)+2*moving
    quant = np.asarray([c['joint'] for c in config['cells']])
    counts,snr = quant[cells,rng.integers(quant.shape[1],size=n)].T
    counts = counts.astype(int)
    toss = rng.random(n)
    visible = True
    for i,k in enumerate(cells):
        c = config['cells'][k]
        if toss[i] < (c['loss'] if visible else c['return']):
            visible = not visible
        if not visible:
            counts[i]=0
    ix = np.repeat(np.arange(n),counts)
    size=len(ix)
    weights = np.asarray(s['weights'])
    bone = rng.choice(16,size,p=weights/weights.sum())
    a,b = PARENTS[bone],bone+1
    u = rng.random((size,1))
    def mix(x):
        return (1-u)*x[ix,a]+u*x[ix,b]
    p = mix(rig)
    v = mix(velocity)
    direct = p/np.linalg.norm(p,axis=1,keepdims=True).clip(.1)
    # Displacement normal to bone approximates the sensor-facing surface.
    axis = rig[ix,b]-rig[ix,a]
    axis /= np.linalg.norm(axis,axis=1,keepdims=True).clip(.001)
    normal = axis*(direct*axis).sum(1,keepdims=True)-direct
    normal /= np.linalg.norm(normal,axis=1,keepdims=True).clip(.01)
    p += normal*np.where(bone<3,s['torso_radius'],s['limb_radius'])[:,None]
    signal = snr[ix]*rng.lognormal(0,s['log_sigma'],size)
    sigma = (s['position_sigma']+distance[ix]*s['angular_sigma'])/np.sqrt(np.clip(signal/20,.5,2))
    p += rng.normal(size=p.shape)*sigma[:,None]
    p[:,2] += s['z_offset']
    p[:,1] = p[:,1].clip(.01)
    speed = (v*direct).sum(1)+rng.normal(0,s['velocity_sigma'],size)
    pts = np.column_stack([p,speed,signal]).astype('f')
    return np.split(pts,np.cumsum(counts)[:-1])

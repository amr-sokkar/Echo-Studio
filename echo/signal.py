"""Complex dechirped synthesis and a label-free receiver."""
import numpy as np
C=299792458.
FC=60.75e9
S=54.71e12
FS=2.95e6
N,M,K=96,48,24
LAMBDA=C/FC
T=3*89.1e-6
DR=C*FS/(2*S*N)
DV=LAMBDA/(2*M*T)
RADAR=np.array([0.,0.,1.53])
DT=.055
WIN=(np.hanning(M)[:,None]*np.hanning(N)).astype('f')
ROW,COL=np.indices((3,4)).reshape(2,-1)

def echo(p,v,amp,phase,rng=None,noise=.13):
    r=np.linalg.norm(p,axis=1)
    unit=p/r[:,None]
    speed=(v*unit).sum(1)
    fast=np.exp(2j*np.pi*(r[:,None]/DR)*np.arange(N)/N)
    slow=np.exp(2j*np.pi*(speed[:,None]/DV)*np.arange(M)/M)
    spatial=np.exp(1j*np.pi*(unit[:,0:1]*COL+unit[:,2:3]*ROW))
    carrier=amp*(3.5/r)**2*np.exp(1j*(phase+4*np.pi*r/LAMBDA))
    a=(spatial[:,:,None]*slow[:,None,:]*carrier[:,None,None]).astype('F')
    iq=(a.reshape(len(p),-1).T@fast.astype('F')).reshape(12,M,N)
    if rng is not None:
        iq+=rng.standard_normal((*iq.shape,2),dtype='f').view('F')[...,0]*noise
    return iq

def receive(iq):
    window=WIN if iq.shape[1]==M else (np.hanning(iq.shape[1])[:,None]*np.hanning(N)).astype('f')
    fft=np.fft.fftshift(np.fft.fft2(iq*window,s=(M,N),axes=(-2,-1)),axes=1)
    energy=np.mean(abs(fft)**2,axis=0)
    peaks=energy>max(np.median(energy)*24,energy.max()*.0015,1e-4)
    peaks[:,:6]=False
    for axis in [0,1]:
        for sign in (-1,1):peaks&=energy>np.roll(energy,sign,axis)
    y,x=np.nonzero(peaks)
    ix=np.argsort(-energy[y,x])[:K]
    y,x=y[ix],x[ix]
    a=fft[:,y,x].T.reshape(-1,3,4)
    def phi(z):return np.angle(z.sum((1,2)))/np.pi
    u=phi(a[:,:,1:]*a[:,:,:-1].conj())
    w=phi(a[:,1:]*a[:,:-1].conj())
    def offset(axis):
        b=np.log(energy[y,x]+1e-8)
        l,r=[np.log(np.roll(energy,i,axis)[y,x]+1e-8) for i in [1,-1]]
        return np.clip(.5*(l-r)/np.minimum(l-2*b+r,-1e-8),-.5,.5)
    r=(x+offset(1))*DR
    speed=(y-M//2+offset(0))*DV
    feat=np.zeros((K,6),'f')
    feat[:len(x)]=np.column_stack([r,u,w,speed,np.log1p(energy[y,x])/14,np.ones(len(x))])
    return feat,energy

def xyz(feat):
    r,u,w=feat[...,:3].reshape(-1,3).T
    return (r[:,None]*np.column_stack((u,np.sqrt(np.maximum(0,1-u*u-w*w)),w))).reshape(*feat.shape[:-1],3)

"""home.py: the papyrus is fitted to the ink, not the ink to the papyrus. The bare place is bent so that its sheet lies where the donor's sheet lay, and its greys and grain are brought to those of the donor's own bare papyrus, depth by depth.
Then the donor's columns go in untouched, joined without a seam (seam.py)."""
import sys; S=sys.modules['same'] if 'same' in sys.modules else __import__('same'); import numpy as np,cv2,seam as SE; K,G=S.K,S.G; f4=np.float32
def full(f,ok,s=9.):
    """a face known in parts -> everywhere, smooth"""
    o=ok.astype(f4); a=G(np.where(ok,f,0).astype(f4),s)/(G(o,s)+1e-4); b=float(f[ok].mean()); w=np.clip(G(o,s)*4,0,1); return (w*a+(1-w)*b).astype(f4)
def bring(H,X,fd,Rb,grain=True):
    """the bare place in the donor's frame -> float stack, face"""
    ok=(X>0).all(0)&(fd>1); f=np.where(ok,fd,0); f=full(f,ok); f=np.where(ok,fd,f).astype(f4); f=G(f,1.5); f0,k0=K.face(H); fh=full(f0,k0,5.); A=S.slid(H,(f-fh).astype(f4)); z=np.arange(17,dtype=f4)[:,None,None]; u=np.rint(f[None]-z).astype(int); dv=X.astype(f4); lh,ld={}, {}
    for d in range(-8,15):
        a=(u==d); c=(u==d)&Rb[None]
        if a.sum()>300: lh[d]=A[a].mean()
        if c.sum()>300: ld[d]=dv[c].mean()
    ks=sorted(set(lh)&set(ld)); dep=np.clip(f[None]-z,ks[0],ks[-1]); lo=np.interp(dep,ks,[lh[d] for d in ks]); g=1.
    if grain:
        near=(u>=0)&(u<=5); fine=lambda V:np.stack([q-G(q,5.) for q in V]); a=fine(A)[near].std(); b=fine(dv)[near&Rb[None]].std(); g=float(np.clip(b/a,.6,1.7))
    return ((A-lo)*g+np.interp(dep,ks,[ld[d] for d in ks])).astype(f4),f
def join(A,X,m,lo=3,hi=10,f=None):
    """donor X untouched under the cut, prepared place A around it"""
    T=X.astype(f4); good=(X>0).all(0); out=cv2.distanceTransform((~m).astype(np.uint8),cv2.DIST_L2,5); z=np.arange(17,dtype=f4)[:,None,None]; w=np.exp(-.5*((f[None]-z-1.5)/3.)**2); cost=G((np.abs(T-A)*w).sum(0)/w.sum(0),.8)+1.; cost=np.where(good,cost,400.); e=np.zeros_like(m); e[3:-3,3:-3]=True
    inner=(out<=lo)&good; outer=(out>=hi)|~e; q=SE.cutmask(cost,inner&~outer,outer)&good; b=q.astype(f4); T=np.where(good[None],T,A); sg=(.8,1.6,3.2,6.4); L=[T,*[np.stack([G(a,s) for a in T]) for s in sg]]; P=[A,*[np.stack([G(a,s) for a in A]) for s in sg]]; W=0
    for i,s in enumerate((.5,.8,1.6,3.2)): v=G(b,s)[None]; W=W+v*(L[i]-L[i+1])+(1-v)*(P[i]-P[i+1])
    v=G(b,4.)[None]; return W+v*L[4]+(1-v)*P[4],q

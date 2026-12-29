"""seam.py: lay the donor's columns with NO visible seam. The stroke keeps its own natural rim: the cut runs 3 to 10 px outside it, through bare papyrus on both sides, along the way where the two papyri agree best (minimal cut);
then every pattern size is joined over a width of its own (fine ones over a hair, broad ones over a wide band)"""
import sys; S=sys.modules['same'] if 'same' in sys.modules else __import__('same'); import numpy as np,cv2; from scipy.sparse import csr_matrix; from scipy.sparse.csgraph import maximum_flow,breadth_first_order; K,G,Q=S.K,S.G,S.Q; f4=np.float32
def cutmask(cost,inner,outer):
    """inner bool stays the donor's, outer bool the host's; between them the cheapest cut -> bool, donor"""
    n=cost.size; idx=np.arange(n).reshape(cost.shape); band=~(inner|outer); near=cv2.dilate(band.astype(np.uint8),np.ones((3,3),np.uint8))>0; c=np.clip(cost*20,1,20000); I=[];J=[];W=[]
    for a,b in ((np.s_[:,:-1],np.s_[:,1:]),(np.s_[:-1],np.s_[1:]),(np.s_[:-1,:-1],np.s_[1:,1:]),(np.s_[:-1,1:],np.s_[1:,:-1])):
        k=near[a]&near[b]; w=((c[a]+c[b])[k]).astype(np.int32); w=(w/(1.41 if len(I)>=4 else 1)).astype(np.int32)+1; p,q=idx[a][k],idx[b][k]; I+=[p,q];J+=[q,p];W+=[w,w]
    big=2**29; s,t=n,n+1; p=idx[inner&near]; q=idx[outer&near]; I+=[np.full(len(p),s),q];J+=[p,np.full(len(q),t)];W+=[np.full(len(p),big),np.full(len(q),big)]
    M=csr_matrix((np.concatenate(W).astype(np.int32),(np.concatenate(I),np.concatenate(J))),shape=(n+2,n+2)); f=maximum_flow(M,s,t,method='dinic').flow; r=M-f; r.data=np.where(r.data>0,1,0); r.eliminate_zeros(); o=breadth_first_order(r,s,return_predecessors=False); m=np.zeros(n+2,bool); m[o]=True; return (m[:n].reshape(cost.shape)&near)|(inner&~near)|inner
def lay(H,X,fd,Rb,m,gain=1.,lo=3,hi=10):
    f0,k0=K.face(H); fh=K.smooth(f0,k0); z=np.arange(17,dtype=f4)[:,None,None]; hv=H.astype(f4); dv=X.astype(f4); T=S.slid(X,(fh-fd).astype(f4)); good=S.slid(np.broadcast_to((X>0).all(0).astype(f4),X.shape),np.zeros_like(fh))[0]>.99
    out=cv2.distanceTransform((~m).astype(np.uint8),cv2.DIST_L2,5); u=np.rint(fh[None]-z).astype(int); ud=np.rint(fd[None]-z).astype(int); rh=out<=30; lh,ld={}, {}
    for d in range(-8,15):
        a=(u==d)&rh[None]; c=(ud==d)&Rb[None]
        if a.sum()>300: lh[d]=hv[a].mean()
        if c.sum()>300: ld[d]=dv[c].mean()
    ks=sorted(set(lh)&set(ld)); dep=np.clip(fh[None]-z,ks[0],ks[-1]); T=(T-np.interp(dep,ks,[ld[d] for d in ks]))*gain+np.interp(dep,ks,[lh[d] for d in ks]); T=T.astype(f4)
    w=np.exp(-.5*((fh[None]-z-1.5)/3.)**2); cost=G((np.abs(T-hv)*w).sum(0)/w.sum(0),.8)+1.; cost=np.where(good,cost,400.); edge=np.zeros_like(m); edge[3:-3,3:-3]=True
    inner=(out<=lo)&good; outer=(out>=hi)|~edge; q=cutmask(cost,inner&~outer,outer); q=q&good; b=q.astype(f4); L=[T,*[np.stack([G(a,s) for a in T]) for s in (.8,1.6,3.2,6.4)]]; P=[hv,*[np.stack([G(a,s) for a in hv]) for s in (.8,1.6,3.2,6.4)]]; W=0
    for i,s in enumerate((.5,.8,1.6,3.2)): v=G(b,s)[None]; W=W+v*(L[i]-L[i+1])+(1-v)*(P[i]-P[i+1])
    v=G(b,5.)[None]; W=W+v*L[4]+(1-v)*P[4]; far=out>hi+12; W=np.where(far[None],hv,W); return W.astype(f4),q

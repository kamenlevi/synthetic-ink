"""fit.py: lay real ink's whole columns, then put right, stroke by stroke, what the laying itself disturbs, until brightness by depth, pattern by size and the bulge of the surface are those of the real stroke at home"""
import sys; S=sys.modules['same'] if 'same' in sys.modules else __import__('same'); import numpy as np,cv2,seam as SE; Q,K,G=S.Q,S.K,S.G; f4=np.float32; D=Q.D
def look(V,m,beside):
    f=Q.face(V); F,g,ok=Q.planes(V,f); use=ok&(V>0).all(0); inn=cv2.distanceTransform(m.astype(np.uint8),cv2.DIST_L2,5); out=cv2.distanceTransform((~m).astype(np.uint8),cv2.DIST_L2,5); c=(inn>2)&use; r=(out>12)&(out<=40)&use&beside
    p=np.array([np.nanmean(a[c])-np.nanmean(a[r]) for a in F]); a=(F[list(D).index(-2)]+F[list(D).index(-1)])/2; a=np.where(np.isfinite(a),a,np.nanmean(a)).astype(f4); L=[a]+[G(a,s) for s in (1.,2.,4.,8.)]; t=np.array([np.log2(np.sqrt(((x-y)[c]**2).mean())/np.sqrt(((x-y)[r]**2).mean())) for x,y in zip(L[:-1],L[1:])]); return dict(p=np.nan_to_num(p),t=t,lift=float(np.nanmean(f[c])-np.nanmean(f[r])),g=g,n=int(c.sum()),r=int(r.sum()))
def allink(m,a):
    """all sure ink of the donor's crop, not only the piece that is measured: letters keep their neighbours"""
    if a is None: return m
    e=np.zeros_like(m); e[8:-8,8:-8]=True; q=cv2.dilate(K.whole((a==1)&e,150).astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))>0; return q|m
def fit(H,X,fd,Rb,ma,beside,rounds=3,soft=1.6,context=True,tex=True,cut=False,lift=True,**kw):
    """H bare place, X donor crop, beside = the donor's bare px -> stack"""
    m,a=ma; n_=allink(m,a) if context else m; want=look(X,m,beside); W,qm=(SE.lay(H,X,fd,Rb,n_) if cut else (S.lay(H,X,fd,Rb,n_,1.,soft),n_)); all_=~n_|m; v=np.clip(G(n_,2.5 if cut else soft),0,1); v=np.where(v<.02,0,v).astype(f4); z=np.arange(17,dtype=f4)[:,None,None]
    if want['n']<300 or want['r']<300: return W
    A=W.astype(f4)
    for k in range(rounds):
        h=look(np.clip(np.rint(A),1,255).astype(np.uint8),m,all_)
        if k<2 and (tex or lift):
            c=float(np.clip(want['lift']-h['lift'],-1.5,1.5)) if lift else 0.; A=S.slid(A,c*v) if abs(c)>.03 else A
            r=np.clip(2**(want['t']-h['t']),.6,1.7) if tex else np.ones(4); L=[A]+[np.stack([G(q,s) for q in A]) for s in (1.,2.,4.,8.)]; A=A+v[None]*sum((float(q)-1)*(x-y) for q,x,y in zip(r,L[:-1],L[1:])); h=look(np.clip(np.rint(A),1,255).astype(np.uint8),m,all_)
        e=want['p']-h['p']; A=A+v[None]*np.interp(z-h['g'][None],D,e).astype(f4)
    return np.where(H>0,np.clip(np.rint(A),1,255),0).astype(np.uint8)

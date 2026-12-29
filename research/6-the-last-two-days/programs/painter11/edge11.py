"""edge11.py PART OF : THE EDGE of real ink without any net, with its control. By distance t from the mark's edge: ink's grey by depth at t, projected on the same crop's depth shape deep inside (t < -8). Papyrus itself is brighter here and darker there over tens of px, so bare papyrus gives such a slope too: the same marks laid on bare places (272 of 0139) are measured alike and taken off. Raw sums, so the two can be subtracted."""
import sys; part,of=int(sys.argv[1]),int(sys.argv[2]); sys.argv=['x']; sys.path[:0]=['LABS/painter11']; import paint11 as PA,numpy as np; f4=np.float32; S=PA.Styles(None); T=np.arange(-14,34,3); out={}
def prof(F,ink,ok,far):
    t=np.where(ink,-PA.dt(ink),PA.dt(~ink)); far=far&(t>34)
    if far.sum()<400 or (t<-8).sum()<200: return None
    b0=F[:,far].mean(1); s=F[:,(t<-8)&ok].mean(1)-b0; return np.r_[(s*s).sum(),[((F[:,(t>=u)&(t<u+3)&ok].mean(1)-b0)*s).sum() if ((t>=u)&(t<u+3)&ok).sum()>40 else np.nan for u in T]]
flat=lambda X,f,ok:(lambda ff:PA.S_.slid(np.where(ok[None],X,X[:,ok].mean(1)[:,None,None]).astype(f4),(PA.Z0-ff).astype(f4)))(PA.HO.full(np.where(ok,f,0),ok,5.)); ink_=[];ctl=[];M=[]
for k in np.flatnonzero(S.ro=='0139')[part::of]:
    i=int(S.z['row'][k]); X=np.asarray(S.V[i]).astype(f4); R=np.asarray(S.R[i]); f=S.f[i]; ok=(X>0).all(0)&(f>1); q=prof(flat(X,f,ok),(R==1)&ok,ok,(R==2)&ok); M.append((R==1))
    if q is not None: ink_.append(q)
z=np.load('DISK/Prizes/SAMEINK/B139T/GROUND3.npz'); r=np.random.default_rng(part)
for h in range(part,len(z['V']),of):
    F=flat(z['V'][h].astype(f4),z['f'][h],z['ok'][h]&(z['f'][h]>1))
    for _ in range(3):
        q=prof(F,M[int(r.integers(len(M)))]&z['ok'][h],z['ok'][h],z['ok'][h])
        if q is not None: ctl.append(q)
np.savez(f'{PA.ST}edge_{part}.npz',ink=np.array(ink_),ctl=np.array(ctl)); print(part,len(ink_),'ink crops',len(ctl),'marks on bare papyrus',flush=True)

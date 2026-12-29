"""final_marks.py: the file as it is handed over (plates.lay with SKIN27.npz, every lot its own) once through the seven marks: sixteen bare patches of 0139 that the skin rule never saw, two outlines each, ink and twin at full strength. No net."""
import sys,time,json; sys.path[:0]=['LABS/inkphysics/plates','LABS/inkphysics/code']; sys.argv=['x','none']; import numpy as np,plates as Q
import sheet21 as S,choose10 as C0,form3 as F; A=C0.A
H=F.H; LB=json.load(open(f'{H}/out/BARE92.json')); Ms,_,big=C0.outlines(); R=S.real(); KEYS=S.KEYS; TOL=S.TOL(R); T=time.time(); say=lambda *a:print(*a,flush=True); r=np.random.default_rng(277); S0=[];K0=[];SS=dict(ink=[],twin=[]); m_=[]
for j in (14,36,37,40,41,47,48,89,91,92,4,9,10,11,20,59):
    V=np.load(C0.pf(LB[j]))['C'][6:23][:,8:168,8:168].copy(); f0=F.flat(V); G=Q.ground(V,None,7.5)
    for o in r.permutation(big)[:2]:
        J=Ms[int(o)]; i=F.er(J&A.BOX&f0[1])
        if i.sum()<400: continue
        E=F.er(J&A.BOX)&(V.min(0)>0); sd=int(r.integers(2**31)); L=[Q.lay(V,J,1.,np.random.default_rng(sd),tw,None,7.5,G) for tw in (False,True)]
        if not L[0][1].any(): continue
        s=C0.sums(F.step(f0[2],J,i),f0[3],i); S0.append(s/s[0]); K0.append((E&f0[1]).sum()/E.sum()); m_.append((L[0][0].astype(float)-V)[:,J].sum(0).mean())
        for n,(W,k) in zip(SS,L): f=F.flat(W); u=i&f[1]; a=C0.sums(F.step(f[2],J,u),f[3],u); SS[n].append((a/a[0],(E&f[1]).sum()/E.sum()))
say(f'{len(S0)} places; matter a px of the whole outline {np.mean(m_):+.1f} grey  {time.time()-T:.0f}s'); say('real ink  '+' '.join(f'{k} {R[k][0]:+.2f} [{R[k][1]:+.2f}, {R[k][2]:+.2f}]' for k in KEYS))
for n,z in SS.items(): m=dict(C0.marks(sum(x[0] for x in z),sum(S0)),kept=float(np.mean([x[1] for x in z])/np.mean(K0))); say(f'{n:9s} '+' '.join(f'{k} {m[k]:+.2f}' for k in KEYS)+'   in allowed widths: '+' '.join(f'{(m[k]-R[k][0])/TOL[k]:+.1f}' for k in KEYS))

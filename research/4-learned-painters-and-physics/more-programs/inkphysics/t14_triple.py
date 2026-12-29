"""Three scans of one object: which one carries the part that isn't shared? In papyrus tiles, by band: likeness (coherence) of every pair after the best linear filter; own share of scan C = 1 - g(C1) g(C2) / g(12) (triple collocation), with g the band likeness."""
import sys; sys.path.insert(0,'code'); import json,numpy as np,mach as M,os,t13_bands as T; from scipy import ndimage as ndi
S=[l for l in json.load(open('out/FIRST12.json')) if os.path.exists(f'{T.CA}/{os.path.basename(M.pf(l))}')]; D=[T.load(l) for l in S]; TL=T.tiles(); n=24
w=np.hanning(n+2)[1:-1]; w=np.outer(w,w); f=np.fft.fftfreq(n); r=np.hypot(f[:,None],f[None])
def ft(x,sel): Q=np.array([x[l,y:y+n,k:k+n] for l,y,k in sel]); Q=Q-Q.mean((1,2),keepdims=True); return np.fft.fft2(Q*w)
def fitf(tg,src): return [M.normal(s,t) for s,t in zip(src,tg)]
# every scan brought to C's look: F2 and F1 each through their own best filter to C (fitted on the other patches); then plain band likeness of the three pictures
P={}
for k in ('F2','F1'):
    N=fitf([o['C'] for o in D],[o[k] for o in D]); P[k]=[M.predict(o[k],M.solve([q for j,q in enumerate(N) if j!=i],1e-8)) for i,o in enumerate(D)]
A={}
for i,o in enumerate(D):
    far,deep=T.masks(o)
    for nm,m in (('papyrus',deep),('air',far)):
        sel=[(l,y,k) for l,y,k in TL if m[l,y:y+n,k:k+n].all()]
        if len(sel)<20: continue
        c,a,b=ft(o['C'],sel),ft(P['F2'][i],sel),ft(P['F1'][i],sel)
        for q,(u,v) in {'cc':(c,c),'22':(a,a),'11':(b,b),'c2':(c,a),'c1':(c,b),'12':(a,b)}.items(): p=(u*np.conj(v)).real.sum(0); A.setdefault((nm,q),np.zeros(4)); A[nm,q]+=np.array([p[(r>=x)&(r<y)].sum() for _,x,y in T.B24])
for nm in ('papyrus','air'):
    g=lambda q,u,v:A[nm,q]/np.sqrt(A[nm,u]*A[nm,v]); c2,c1,f12=g('c2','cc','22'),g('c1','cc','11'),g('12','22','11'); print(nm,'band',[b[0] for b in T.B24]); print('  likeness C-F2',c2.round(3),'C-F1',c1.round(3),'F1-F2',f12.round(3))
    print('  shared share of each scan own power: C',(c1*c2/f12).round(3),'F2',(c2*f12/c1).round(3),'F1',(c1*f12/c2).round(3))

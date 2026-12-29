"""gaps6.py SIDE: the test page's five measurements. One process, one letter at a time. No reader, no score."""
import sys, os
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'): os.environ[v]='1'
import numpy as np, cv2, json; cv2.setNumThreads(1)
F='LABS/fine/big'; OUT='LABS/round6/out'; sys.path[:0]=['LABS/fine/code','LABS/learned/code']
side=sys.argv[1]; M=np.load(f'{F}/FM_clear{side}.npz'); sd,t,place,win,bad=M['sd'],M['t'],M['place'].astype(str),M['win'].astype(str),M['bad']; n=len(sd)
A=np.load(f'{F}/F_clear{side}.npy',mmap_mode='r'); off,sh=A.offset,A.shape[1:]; del A; sz=int(np.prod(sh)); X=lambda i: np.fromfile(f'{F}/F_clear{side}.npy',np.uint8,sz,offset=off+i*sz).reshape(sh)
def surf():
    z=np.load(f'LABS/loop_r4/out/T0PRE_r4parent_{side}.npz'); H=np.load(f'{F}/HOST_{side}.npz')['H']; o={}
    for i,w in enumerate(z['win'].astype(str)):
        d=(z['X'][i]!=H[i]).any((1,2))
        if d.sum()>=2: o.setdefault(w,[]).append(int(np.flatnonzero(d)[0])+1)
    return {w:int(np.median(q)) for w,q in o.items()}, H
S,H=surf(); s=np.array([S.get(w,-1) for w in win]); G=lambda a,z: cv2.GaussianBlur(a,(0,0),z,borderType=cv2.BORDER_REFLECT_101)
u,pl=np.unique(place,return_inverse=True); P=len(u); g=np.random.default_rng([920000,ord(side)]); W=np.array([np.bincount(g.integers(0,P,P),minlength=P)[pl] for _ in range(1000)],float)
def ci(v,f=lambda x:x):
    v=np.asarray(v,float); ok=np.isfinite(v); w=W[:,ok]; b=(w*v[ok]).sum(1)/w.sum(1); return f'{f(v[ok].mean()):+.3f} [{f(np.quantile(b,.025)):+.3f}, {f(np.quantile(b,.975)):+.3f}]'
def stat(x,m,deep):          # x (17,128,128)
    y=np.moveaxis(x,0,-1).astype(np.float32); g2=G(y,2.); f=y-g2; md=g2-G(y,4.); I=y[...,8:13].mean(-1); k=deep.astype(np.float32); nb=lambda z: G(I*k,z)/np.maximum(G(k,z),1e-3)
    a,b,c=nb(4.),nb(8.),nb(16.); v=lambda q: .5*np.log(q[deep].var()+1e-3) if deep.sum()>=400 else np.nan
    return y[m].mean(0), .5*np.log((f[m]**2).mean(0)+1e-3), .5*np.log((md[m]**2).mean(0)+1e-3), v(a-b), v(b-c)
R=[]
for i in range(n):
    x=X(i); m=(sd[i]<=-2); m=m if m.sum()>=40 else sd[i]<=0; d=sd[i]<=-4; R.append([stat(x[j],m,d) for j in range(4)])
B,FI,MI=(np.array([[r[j][k] for j in range(4)] for r in R]) for k in (0,1,2)); V1,V2=(np.array([[r[j][k] for j in range(4)] for r in R]) for k in (3,4)); L=slice(8,13)
print(f'=== side {side}: {n} clear letters, {P} places; window surface layer known for {(s>=0).sum()}; values {dict(zip(*[q.tolist() for q in np.unique(s,return_counts=True)]))}')
print('M2 near minus far bare, layers 8-12: brightness', ci(B[:,1,L].mean(1)-B[:,2:,L].mean((1,2))),'| FINE log', ci(FI[:,1,L].mean(1)-FI[:,2:,L].mean((1,2))),'| MID log', ci(MI[:,1,L].mean(1)-MI[:,2:,L].mean((1,2))),'|| control far1 - far2', ci(B[:,2,L].mean(1)-B[:,3,L].mean(1)), ci(FI[:,2,L].mean(1)-FI[:,3,L].mean(1)))
h=[]
for q in H[:600]: y=np.moveaxis(q,0,-1).astype(np.float32); f=y-G(y,2.); h.append((y[...,L].mean(),.5*np.log((f[...,L]**2).mean()+1e-3)))
h=np.array(h); print('   parent host crops', len(h), 'mean brightness %.1f sd %.1f, FINE log %.3f sd %.3f'%(h[:,0].mean(),h[:,0].std(),h[:,1].mean(),h[:,1].std()),'| near bare %.1f sd %.1f, %.3f sd %.3f'%(B[:,1,L].mean(),B[:,1,L].mean(1).std(),FI[:,1,L].mean(),FI[:,1,L].mean(1).std()))
prof=lambda q: (B[q,0]-B[q,1], FI[q,0]-FI[q,1]); lay=np.arange(17); k=s>=0; med=np.median(s[k]) if k.any() else 0; lo,hi=k&(s<=med),k&(s>med)
if lo.sum()>30 and hi.sum()>30:
    for nm,D in (('brightness',B[:,0]-B[:,1]),('FINE',FI[:,0]-FI[:,1]),('CONTROL brightness near-far1',B[:,1]-B[:,2]),('CONTROL FINE near-far1',FI[:,1]-FI[:,2])):
        def cen(w,q): p=(w[q,None]*D[q]).sum(0)/w[q].sum(); p=np.clip(p[4:],0,None); return (p*lay[4:]).sum()/max(p.sum(),1e-6)
        ds=s[hi].mean()-s[lo].mean(); e=(cen(np.ones(n),hi)-cen(np.ones(n),lo))/ds; b=[(cen(w,hi)-cen(w,lo))/ds for w in W[:500] if w[hi].sum() and w[lo].sum()]; print(f'M1 {nm}: surface {s[lo].mean():.2f} ({lo.sum()}) against {s[hi].mean():.2f} ({hi.sum()}), slope {e:+.2f} [{np.quantile(b,.025):+.2f}, {np.quantile(b,.975):+.2f}]  profiles lo', np.round(D[lo].mean(0),2).tolist(),'hi',np.round(D[hi].mean(0),2).tolist())
else: print('M1: too few letters on one side of the median', lo.sum(), hi.sum())
for nm,v in (('4-8 px',V1),('8-16 px',V2)): print(f'M3 unevenness {nm}: letter - near', ci(v[:,0]-v[:,1]),'| letter - far', ci(v[:,0]-v[:,2:].mean(1)),'| control near - far1', ci(v[:,1]-v[:,2]),'| sd of near, grey %.2f'%np.nanmedian(np.exp(v[:,1])))
q=[]
for i in range(n): hot=t[i]>=64; dd=cv2.distanceTransform((~hot).astype(np.uint8),cv2.DIST_L2,5); ink=(t[i]>=128); br=(~hot)&(dd>=8)&~bad[i]; q.append((ink.sum(),br.sum(),16384-ink.sum()-br.sum(),br.sum()>=60))
q=np.array(q,float); print('M4 px in a 128 px crop: ink median %.0f, bare median %.0f mean %.0f, ignored median %.0f; crops with 60 bare px or more %.2f'%(np.median(q[:,0]),np.median(q[:,1]),q[:,1].mean(),np.median(q[:,2]),q[:,3].mean()))

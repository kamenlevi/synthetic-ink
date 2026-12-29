"""friends6.py: THE NET'S FALSE FRIENDS on bare papyrus of PHerc 0139 (big/SCAN4: 397 pieces of .9 mm by lot, 84 open windows of windings the winner's FINAL net was never taught). (1) the list with outlines -> out/FALSE_FRIENDS_45.npz; (2) where they lie: winding, distance to the nearest drawn ink, to unsure ground (label 255), in the rows of writing; each against the other pieces of the SAME window or winding by lot. Labels and stored answers only; no greys are read."""
import sys; sys.argv=['x','none']; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,json,hashlib,collections,patch as P; from scipy import ndimage as ndi
H=P.H; O=json.load(open(f'{H}/out/OPEN_WINDOWS.json')); p=np.load(f'{H}/big/SCAN4_ANE.npz')['p'].astype('f4'); at=np.load(f'{H}/big/SCAN4_AT.npz')['at']; q=np.clip(p,1e-5,1-1e-5); g=np.log(q/(1-q)); n=len(g); M=np.zeros((n,96,96),bool)
for i in range(n):
    lb,c=ndi.label(ndi.gaussian_filter(g[i],1.5)>-.2)
    if c: a=np.bincount(lb.ravel()); a[0]=0; k=int(a.argmax()); M[i]=(lb==k) if a[k]>=900 else False
F=M.any((1,2)); ix=np.flatnonzero(F); f=f'{H}/out/FALSE_FRIENDS_45.npz'; np.savez(f,at=at[ix],outline=M[ix],answer=np.array([g[i][M[i]].mean() for i in ix]),pack=np.array(['y139'+O[at[i][1]][5] for i in ix]),place=np.array([O[at[i][1]][6] for i in ix]),segment=np.array([O[at[i][1]][0] for i in ix]),note=np.array('PHerc 0139, open windows only: spots on papyrus labelled bare which the First Letters winner\'s final net calls ink. NOT INK, OR INK NOBODY DREW: not to be taught with before that is answered. at = winding, window in OPEN_WINDOWS.json, y, x of the 128 px crop; outline = its inner 96 px (16 to 112).')); print(len(ix),'friends',f,hashlib.md5(open(f,'rb').read()).hexdigest())
W={}; D=np.zeros((n,4)); r0=np.random.default_rng(60); LOT=r0.integers(0,len(ix),n)          # every other piece gets a friend's outline by lot, so that distances are measured alike
for i in range(n):
    w,y,x=(int(v) for v in at[i][1:]); 
    if w not in W: L=np.asarray(P.label(O[w][5],O[w][6])); W[w]=(L,ndi.distance_transform_edt(L!=1) if (L==1).any() else np.full(L.shape,2000.),ndi.distance_transform_edt(L!=255) if (L==255).any() else np.full(L.shape,2000.),(L==1).mean(1))
    L,di,du,row=W[w]; b=np.s_[y+16:y+112,x+16:x+112]; m=M[i] if F[i] else M[ix[LOT[i]]]; D[i]=[di[b][m].min(),du[b][m].min(),row[y+16:y+112][m.any(1)].mean(),(L==1).mean()]
r=np.random.default_rng(6); by=collections.defaultdict(list); [by[int(a[1])].append(i) for i,a in enumerate(at)]
def lot(v,groups,reps=20000):
    """mean of v over friends against as many pieces drawn by lot within each group"""
    obs=v[F].mean(); S=np.zeros(reps); k=0
    for G in groups.values():
        G=np.array(G); c=int(F[G].sum())
        if c: S+=np.array([v[r.permutation(G)[:c]].sum() for _ in range(reps)]) if len(G)<40 else np.array([v[r.choice(G,c,replace=False)].sum() for _ in range(reps)]); k+=c
    S/=k; return obs,S.mean(),float((np.abs(S-S.mean())>=abs(obs-S.mean())-1e-12).mean())
wd=collections.defaultdict(list); [wd[int(a[0])].append(i) for i,a in enumerate(at)]; print('rate by winding',{w:f'{F[np.array(G)].sum()} of {len(G)} = {F[np.array(G)].mean():.2f}' for w,G in sorted(wd.items())}); r2=np.random.default_rng(1); T=np.array([len(G) for G in wd.values()]); chi=lambda c:((c-F.sum()*T/n)**2/(F.sum()*T/n)).sum(); ob=np.array([F[np.array(G)].sum() for G in wd.values()]); lab=np.concatenate([[k]*len(G) for k,G in enumerate(wd.values())]); print('windings alike? chance of so uneven a spread: %.4f'%np.mean([chi(np.bincount(r2.permutation(lab)[:F.sum()],minlength=len(T)))>=chi(ob) for _ in range(20000)]))
cw=np.array([F[np.array(G)].sum() for G in by.values()]); ln=np.array([len(G) for G in by.values()]); print('friends a window:',dict(collections.Counter(cw.tolist())),'; windows alike within windings? spread of counts %.2f, by lot'%cw.var(),'%.2f'%np.mean([np.array([Q[np.array(G)].sum() for G in by.values()]).var() for Q in (lambda:[(lambda z:[z.__setitem__(np.array(G)[r2.permutation(len(G))[:F[np.array(G)].sum()]],True) for G in wd.values()] and z)(np.zeros(n,bool)) for _ in range(400)])()]))
for k,nm in enumerate(('distance to the nearest drawn ink, px','distance to unsure ground, px','share of drawn ink in the same rows of the window','share of ink in the window')):
    v=np.minimum(D[:,k],300) if k<2 else D[:,k]; a=lot(v,by); b=lot(v,wd); print(f'{nm}: friends {a[0]:.3f}; other pieces of the same windows {a[1]:.3f} (chance {a[2]:.3f}); of the same windings {b[1]:.3f} (chance {b[2]:.3f})')
v=(D[:,0]<40)*1.; a=lot(v,wd); print(f'nearer than 40 px to drawn ink: friends {a[0]:.2f}, same windings {a[1]:.2f} (chance {a[2]:.3f})'); v=(D[:,2]>0)*1.; a=lot(v,wd); print(f'any drawn ink in their rows: friends {a[0]:.2f}, same windings {a[1]:.2f} (chance {a[2]:.3f})'); np.savez(f'{H}/out/FRIENDS_WHERE.npz',D=D,F=F)

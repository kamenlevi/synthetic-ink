"""Where, seen from the face, do neighbouring layers get less alike? Likeness of layers l, l+1 in a cell (6 and 12 px waves) and log power, against u = mean place of the written face in the cell less (l + 1/2): real ink less bare (same window), and films laid on bare papyrus."""
import sys,os,json; sys.path.insert(0,'code'); import numpy as np,patch as P,ink,bench as BE,fast,feats as FE; import feat4 as F4,chan; from scipy import ndimage as ndi
W=json.load(open('out/OPEN_WINDOWS.json')); v={p:np.load(f'{P.A}/y139{p}/v.npy',mmap_mode='r') for p in 'abcd'}
def full(V): o,n=F4.feats(np.pad(V.astype(np.float32),((0,0),(32,32),(32,32)),mode='reflect')); A=chan.full(o.astype(np.float32)); return A,n          # G17 E68 L2x16
U=np.arange(-5,8.1,1.); 
def bins(A,zb,sel,k0,nl,off):          # mean of channels k0..k0+nl-1 by u
    a=A[sel][:,k0:k0+nl]; u=zb[sel][:,None]-(np.arange(nl)+off)[None]; j=np.digitize(u,U)-1; return np.array([a[j==q].mean() if (j==q).sum()>30 else np.nan for q in range(len(U)-1)])
def geo(V): f=ink.face(V); ok=np.isfinite(f); s=ok.reshape(64,16,64,16).mean((1,3)); return np.where(s>.5,np.where(ok,f,0).reshape(64,16,64,16).mean((1,3))/np.maximum(s,1e-3),np.nan)
CH={'grey':(0,17,0.),'w6':(34,17,0.),'w12':(51,17,0.),'like6':(85,16,.5),'like12':(101,16,.5)}
R=[];L=json.load(open('out/OPEN_WINDOWS.json')); idx=[i for i,w in enumerate(L) if w[7]>.05]; np.random.default_rng(4).shuffle(idx); 
for i in idx[:int(sys.argv[1])]:
    r=W[i]; V=np.asarray(v[r[5]][r[6]]); b=np.asarray(P.label(r[5],r[6])); A,n=full(V); zb=geo(V); I,J=FE.cells(b); ok=(n>.9)&np.isfinite(zb); a,q=ok&(I>.9),ok&(J>.95)
    if a.sum()>60 and q.sum()>200: R.append([bins(A,zb,a,*c)-bins(A,zb,q,*c) for c in CH.values()])
R=np.array(R); m=np.nanmean(R,0); s=np.nanstd(R,0)/np.sqrt(np.isfinite(R).sum(0)); print(len(R),'windows real; u (px the face lies further out than the pair of layers)',*[f'{(x+y)/2:6.1f}' for x,y in zip(U[:-1],U[1:])])
for j,k in enumerate(CH): print(f'real {k:7s}',' '*62,*[f'{x:6.3f}' if k!='grey' else f'{x:6.1f}' for x in m[j]]); print('      error   ',' '*60,*[f'{x:6.3f}' if k!='grey' else f'{x:6.1f}' for x in s[j]])
B=dict(vary=0.,edge=0.,soak=.3); F={'even6 d1':dict(B,mass=6.,depth=-1.),'even12 d1':dict(B,mass=12.,depth=-1.),'cover.4 m6':dict(B,mass=6.,depth=-1.,cover=.5,ownb=(1.25,1.25,1.4,1.3))}; idy,_=fast.pick(5); O={q:[] for q in F}
for i in idy:
    r=W[i]; V=np.asarray(v[r[5]][r[6]]); b=np.asarray(P.label(r[5],r[6])); Bm=ndi.binary_erosion((b==0)&(V.min(0)>0),iterations=3); A,n=full(V); zb=geo(V); ok=(n>.9)&np.isfinite(zb)&(Bm.reshape(64,16,64,16).mean((1,3))>.95)
    for q,p in F.items(): d,_,_=ink.change(V,Bm,p,seed=i); A2,_=full(np.clip(np.rint(V+d),1,255)); z2=geo(np.clip(V+d,1,255)); O[q].append([bins(A2,z2,ok&np.isfinite(z2),*c)-bins(A,zb,ok,*c) for c in CH.values()])
for q in F: m=np.nanmean(O[q],0); [print(f'{q:11s}{k:7s}',' '*58,*[f'{x:6.3f}' if k!='grey' else f'{x:6.1f}' for x in m[j]]) for j,k in enumerate(CH)]

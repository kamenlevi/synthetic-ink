"""mix_share2.py LOTS..: the add-on test with its two controls (development; second look at the windows of D1b). Pixel net on real lot s: alone; + the second generator's lesson (mix); + the same crops of bare papyrus without ink (bmix); maps added: real + calculated, real + the next real lot (what twice the letters bring)."""
import sys,json,os; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,bench as BE,patch as P,feats as FE; from scipy import ndimage as ndi
H=P.H; L=json.load(open(f'{H}/out/UP_LIST.json')); b0=np.load('DISK/Prizes/atra9/new139up/b0.npy',mmap_mode='r'); N=[int(s) for s in sys.argv[1:]]; f=lambda n:f'{H}/big/N/up_{n}.npy'; M={n:np.load(f(n)) for n in [f'{k}_{s}' for k in ('real','mix','bmix','calc2') for s in (1,2,3,4)] if os.path.exists(f(n))}; rk=lambda m:(m-np.median(m))/(np.percentile(m,84)-np.percentile(m,16)+1e-6); nx={1:2,2:3,3:4,4:1}; A={}
A['real alone']=lambda s,j:M[f'real_{s}'][j]; A['real + calculated ink, one lesson']=lambda s,j:M[f'mix_{s}'][j]; A['real + the same bare papyrus, no ink']=lambda s,j:M[f'bmix_{s}'][j]; A['maps added: real + calculated']=lambda s,j:rk(M[f'real_{s}'][j])+rk(M[f'calc2_{s}'][j]); A['maps added: two real lots']=lambda s,j:rk(M[f'real_{s}'][j])+rk(M[f'real_{nx[s]}'][j])
S={}; ab=[]
for j,l in enumerate(L):
    z=np.load(f'{H}/big/U/{j}.npz'); ok=ndi.binary_erosion(np.pad(z['n']>.9,1,constant_values=True),iterations=1)[1:-1,1:-1]; I,J=FE.cells(np.asarray(b0[l[0]])); a,b=ok&(I>.6)&(I+J>.9),ok&(J>.9)&(I<.02); ab.append((a,b) if a.sum()>=4 and b.sum()>=50 else None)
W=np.array([j for j,q in enumerate(ab) if q]); den=np.array([ab[j][0].sum() for j in W]); seg=np.unique([L[j][1] for j in W],return_inverse=True)[1]; G=[np.flatnonzero(seg==u) for u in np.unique(seg)]
for k,g in A.items():
    try: S[k]={s:np.array([BE.auc_w(g(s,j),*ab[j]).sum() for j in W]) for s in N}
    except KeyError as e: print('missing',k,e)
v=lambda k,ix:np.mean([S[k][s][ix].sum()/den[ix].sum() for s in N]); al=np.arange(len(W)); r=np.random.default_rng(0); D1=[r.integers(0,len(W),len(W)) for _ in range(3000)]; D2=[np.concatenate([G[q] for q in r.integers(0,len(G),len(G))]) for _ in range(3000)]; print(len(W),'windows, lots',N)
for k in S:
    d=[v(k,i)-v('real alone',i) for i in D1]; g=[v(k,i)-v('real alone',i) for i in D2]; print(f'{k:38s} {v(k,al):.4f}  lots {[round(S[k][s].sum()/den.sum(),3) for s in N]}  less real alone {v(k,al)-v("real alone",al):+.4f} windows [{np.percentile(d,2.5):+.4f}, {np.percentile(d,97.5):+.4f}] windings [{np.percentile(g,2.5):+.4f}, {np.percentile(g,97.5):+.4f}]')
if 'real + the same bare papyrus, no ink' in S:
    a,b='real + calculated ink, one lesson','real + the same bare papyrus, no ink'; d=[v(a,i)-v(b,i) for i in D1]; g=[v(a,i)-v(b,i) for i in D2]; print(f'made ink itself (with ink less without): {v(a,al)-v(b,al):+.4f} windows [{np.percentile(d,2.5):+.4f}, {np.percentile(d,97.5):+.4f}] windings [{np.percentile(g,2.5):+.4f}, {np.percentile(g,97.5):+.4f}]')

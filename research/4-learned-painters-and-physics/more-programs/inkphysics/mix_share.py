"""mix_share.py: does calculated ink ADD to real ink? Pixel nets on real lot s + the second generator's lesson against the same lot alone, same number of steps; windows of new139up (their labels were opened for D1b: a second look, development). Pairs by lot, whole windows and whole windings drawn again."""
import sys,json,os; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,bench as BE,patch as P,feats as FE; from scipy import ndimage as ndi
H=P.H; L=json.load(open(f'{H}/out/UP_LIST.json')); b0=np.load('DISK/Prizes/atra9/new139up/b0.npy',mmap_mode='r'); N=[int(s) for s in sys.argv[1:]]; S={}; NM=[f'real_{s}' for s in N]+[f'mix_{s}' for s in N]+['calc2_1','calc2_2','calc2_3','calc2_4']; M={n:np.load(f'{H}/big/N/up_{n}.npy') for n in NM}; S={n:np.zeros((len(L),2)) for n in NM}|{f'mean_{s}':np.zeros((len(L),2)) for s in N}
rk=lambda m:(m-np.median(m))/(np.percentile(m,84)-np.percentile(m,16)+1e-6)
for j,l in enumerate(L):
    z=np.load(f'{H}/big/U/{j}.npz'); ok=ndi.binary_erosion(np.pad(z['n']>.9,1,constant_values=True),iterations=1)[1:-1,1:-1]; I,J=FE.cells(np.asarray(b0[l[0]])); a,b=ok&(I>.6)&(I+J>.9),ok&(J>.9)&(I<.02)
    if a.sum()<4 or b.sum()<50: continue
    for n in NM: S[n][j]=[BE.auc_w(M[n][j],a,b).sum(),a.sum()]
    for s in N: S[f'mean_{s}'][j]=[BE.auc_w(rk(M[f'real_{s}'][j])+rk(M['calc2_'+str(s)][j]),a,b).sum(),a.sum()]
use=S[NM[0]][:,1]>0; seg=np.unique([l[1] for l in L],return_inverse=True)[1]; den=S[NM[0]][:,1]; r=np.random.default_rng(0); W=np.flatnonzero(use); G=[W[seg[W]==u] for u in np.unique(seg[W])]; v=lambda ns,ix:np.mean([S[n][ix,0].sum()/den[ix].sum() for n in ns])
R,X,C,E=[f'real_{s}' for s in N],[f'mix_{s}' for s in N],[f'calc2_{s}' for s in N],[f'mean_{s}' for s in N]
for s in N: print(f'lot {s}: real alone {v([f"real_{s}"],W):.4f}, real + calculated in one lesson {v([f"mix_{s}"],W):.4f}, the two nets\' maps added {v([f"mean_{s}"],W):.4f}, calculated alone {v([f"calc2_{s}"],W):.4f}')
for nm,A in (('real + calculated in one lesson',X),('maps of a real and a calculated net added',E)):
    d=[v(A,i)-v(R,i) for i in (W[r.integers(0,len(W),len(W))] for _ in range(3000))]; g=[v(A,i)-v(R,i) for i in (np.concatenate([G[k] for k in r.integers(0,len(G),len(G))]) for _ in range(3000))]; print(f'{nm}: {v(A,W):.4f} against real alone {v(R,W):.4f}: {v(A,W)-v(R,W):+.4f} windows [{np.percentile(d,2.5):+.4f}, {np.percentile(d,97.5):+.4f}], windings [{np.percentile(g,2.5):+.4f}, {np.percentile(g,97.5):+.4f}]; as a share of what real ink brings {(v(A,W)-.5)/(v(R,W)-.5):.2f}')

"""count_kept.py OUT START.npy CHILD.npy .. (lab copy, 27 Dec; the test page's look and the judge's extra number of 15:07:34). Each .npy = a net's chances on the kept windows (float, 0 to 1) [200, 128, 128] or the inner [200, 96, 96]; the order is kv.npy's.
Prints over all windows together: how often an ink px beats a twin's px (all px in one pile, as the trainer's look; and inside each window, then the mean), the middle answer on ink, twin and UNTOUCHED px. Child less start in pairs over the windows, 95 % by redrawing windows"""
import sys,numpy as np
out,F=sys.argv[1],sys.argv[2:]; kb=np.load(f'{out}/kb.npy')[:,16:112,16:112]; n=len(kb); ch=np.unpackbits(np.load(f'{out}/PLACES.npz')['ch'][-n:],axis=3).any(1)[:,16:112,16:112]; kv=np.load(f'{out}/kv.npy',mmap_mode='r'); data=np.stack([(np.asarray(v[:16])>0).all(0)[16:112,16:112] for v in kv]); free=~ch&data
def rank(b,i): b=np.sort(b); return float((np.searchsorted(b,i,'left').mean()+np.searchsorted(b,i,'right').mean())/2/len(b))
R=[]
for f in F:
    a=np.load(f).astype(np.float32); assert len(a)==n; a=a[:,16:112,16:112] if a.shape[1]==128 else a; assert a.shape==kb.shape and np.isfinite(a).all(); w=np.array([rank(a[k][kb[k]==0],a[k][kb[k]==1]) for k in range(n)]); R.append(w); print(f"{f.split('/')[-1]}: ink above twin, one pile {rank(a[kb==0],a[kb==1]):.4f}, inside the windows {w.mean():.4f} | middle answer ink {np.median(a[kb==1]):.4f}, twin {np.median(a[kb==0]):.4f}, untouched {np.median(a[free]):.4f}; share of px at .5 or more {np.mean(a[kb==1]>=.5):.4f}, {np.mean(a[kb==0]>=.5):.4f}, {np.mean(a[free]>=.5):.4f}")
r=np.random.default_rng(1)
for f,w in zip(F[1:],R[1:]): d=w-R[0]; z=[d[r.integers(0,n,n)].mean() for _ in range(4000)]; print(f"{f.split('/')[-1]} less start, inside the windows: {d.mean():+.4f} [{np.quantile(z,.025):+.4f}, {np.quantile(z,.975):+.4f}], up in {np.mean(d>0):.2f} of the windows")
kd=np.load(f'{out}/PLACES.npz')['kind'][-n:]          # A = real ink's columns, B = light film (told by brightness alone)
for i,q in enumerate('AB'): print(f"kind {q} ({int((kd==i).sum())} windows), inside the windows: "+', '.join(f"{f.split('/')[-1]} {w[kd==i].mean():.4f}" for f,w in zip(F,R)))

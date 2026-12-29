import os; [os.environ.__setitem__(v,'1') for v in ('OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS')]
import sys, numpy as np, cv2; cv2.setNumThreads(1)
def wid(K): d=cv2.distanceTransform(np.pad(K,1).astype(np.uint8),2,5); return 4*float(d[d>0].mean())-1
for f in sys.argv[1:]:
    z=np.load(f); K=z['K'].astype(bool); v=z['view']; k=z['k']; pr=z['pair']; seen=set(); w=[];a=[];tot=[];cut=0
    for i in range(len(K)):
        tot.append(K[i].sum())
        if K[i,0].any() or K[i,-1].any() or K[i,:,0].any() or K[i,:,-1].any(): cut+=1; continue
        if K[i].sum()<338: continue
        w.append(wid(K[i])); a.append(K[i].sum())
    w=np.array(w); print(f"{f.split('/')[-1]:28s} crops {len(K)} views {sorted(set(v.tolist()))} cut by the crop edge {cut/len(K):.0%} | whole letters {len(w)}: width mean {w.mean():.2f}, quartiles {np.percentile(w,25):.1f} / {np.median(w):.1f} / {np.percentile(w,75):.1f}, SE {w.std()/len(w)**.5:.2f} | area median {np.median(a):.0f} | label ink px a crop, mean {np.mean(tot):.0f}",flush=True)

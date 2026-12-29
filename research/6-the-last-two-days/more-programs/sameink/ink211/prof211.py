"""profile.py TAG : greys and grain by distance from the stroke's edge (minus = inside), real strokes at home beside ours: where do the two still differ?"""
import sys,glob; sys.path[:0]=["LABS/sameink/ink211"]; import lay3 as L,tell3 as T,numpy as np,cv2; B=L.B; t=sys.argv[1]; Z=[np.load(f) for f in sorted(glob.glob(f'{B}{t}_[0-9].npz'))]; bins=[-24,-12,-7,-3,0,3,6,10,15,21,30]; Q=T.Q; dl=list(Q.D); R={k:[] for k in ('real','ours')}
for z in Z:
    for j in range(len(z['mask'])):
        for k in R:
            m=z['mask0' if k=='real' else 'mask'][j]; V=z[k][j]; V=np.concatenate([V,V[-1:]]); f=Q.face(V); F,g,ok=Q.planes(V,f); ok&=(V>0).all(0); F=np.where(np.isfinite(F),F,np.nanmean(F)).astype(np.float32); d=np.where(m,-cv2.distanceTransform(m.astype(np.uint8),cv2.DIST_L2,5),cv2.distanceTransform((~m).astype(np.uint8),cv2.DIST_L2,5)); fz=np.where(ok,f,g); h=(fz-L.G(fz,4.))**2; row=[]
            G=L.G; a=[F[dl.index(q)] for q in (-5,-2,0,2)]; bd=[(G(x,.7)-G(x,1.4))**2 for x in a[1:]]; b2=[(G(x,1.4)-G(x,2.8))**2 for x in a[1:]]
            for lo,hi in zip(bins[:-1],bins[1:]):
                c=(d>lo)&(d<=hi)&ok; row.append([x[c].mean() if c.sum()>60 else np.nan for x in (*a,*bd,*b2,h)])
            R[k].append(row)
names=['grey -5','grey -2','grey 0','grey +2','fine -2','fine 0','fine +2','mid -2','mid 0','mid +2','rough']; A={k:np.nanmean(np.array(v),0) for k,v in R.items()}; print(' '*12,*(f'{b:>7d}' for b in bins[1:]))
for i,n in enumerate(names):
    for k in R: print(f'{n:8s}{k:5s}',*(f'{v:7.1f}' if i<4 else f'{v:7.2f}' for v in A[k][:,i]))

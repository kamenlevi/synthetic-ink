"""faces12.py : is the face on which the 887 kinds of ink were measured (the bank's own f, D.npz) the face on which PAINTER 12 paints (K.face, K.smooth as in hosts12.py)? The gap between the two on the same crops, bare papyrus beside the ink and in the ink. No net."""
import sys,glob,numpy as np; sys.path[:0]=['LABS/PUBLISH_DEC/ink-painter']; from ink_painter import face as FA; A='DISK/Prizes/SAMEINK/BANK_CLEAN/'; V=np.load(A+'V.npy',mmap_mode='r'); R=np.load(A+'R.npy',mmap_mode='r'); fb=np.load(A+'D.npz')['f']; F=[np.load(f) for f in sorted(glob.glob('DISK/Prizes/PAINTER11/stats_[0-9].npz'))]; row=np.concatenate([f['row'] for f in F]); ro=np.concatenate([f['roll'] for f in F]).astype(str); g=np.random.default_rng(5)
for s in ('0139','0009B','0841'):
    o=[]
    for k in g.permutation(np.flatnonzero(ro==s))[:70]:
        X=np.asarray(V[row[k]]); q=np.asarray(R[row[k]]); b=fb[row[k]]
        try: f,found=FA.whole_face(X)
        except ValueError: continue
        ok=(X>0).all(0)&(b>1)&found; i,p=(q==1)&ok,(q==2)&ok
        if i.sum()>300 and p.sum()>300: d=f-b; o.append((np.median(d[p]),np.median(d[i]),np.median(b[p]),np.median(f[p]),np.mean(np.abs(d[ok])<.75)))
    o=np.array(o); print(s,len(o),'crops | paint face less measured face, layers: beside the ink middle %.2f (quarters %.2f, %.2f), in the ink %.2f (%.2f, %.2f)'%(np.median(o[:,0]),*np.percentile(o[:,0],[25,75]),np.median(o[:,1]),*np.percentile(o[:,1],[25,75])),'| measured face at layer %.2f, paint face at %.2f'%(np.median(o[:,2]),np.median(o[:,3])),'| px within .75 of a layer: %.2f'%np.median(o[:,4]),flush=True)

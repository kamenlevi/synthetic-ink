"""same_p0.py: is REAL2's P0 (real2.py, nothing listed added) the same training as real1s.py's PUB (today's letters, labels moved)? The same 14 batches of three starts, byte for byte."""
import os,sys; sys.path.insert(0,'LABS/realp4/code'); import real2 as X, resource, numpy as np
R,Q=X.R,X.Q; R2,px,a2,torch=Q.frozen(); C=R2.C; U=px.us(); D,tr,src=R.pack0(a2,px,R2); now=R.Pool(D,px,U,tr,src); print('pools: letters',[len(L) for L in now.ink],'bare',len(now.spots),'| arm PUB in real1:',R.ARMS['PUB'])
mk=lambda: (np.zeros((16,17,128,128),np.uint8),np.zeros((16,128,128),np.uint8),np.zeros((16,7),np.float32)); ok=n=0
for s in (511,512,513):
    t=R2.M.ts('0B',s); a,b=R.Stream([now],t,px,C),X.Half([now],t,px,C,None)
    for k in (0,1,199,7000,19199): p,q=mk(),mk(); a.at(k,*p); b.at(k,*q); n+=1; ok+=all((x==y).all() for x,y in zip(p,q)) and p[0].any()
print('PASS' if ok==n==15 else 'FAIL',ok,'of',n,'batches equal; peak GB',round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e9,2))

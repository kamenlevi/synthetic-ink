import sys; sys.path.insert(0,'LABS/first_painters/code/proxy4'); sys.argv=['x','y','z']; import numpy as np, lawfit2 as F
P,g,st=F.new0('DISK/prizes_renders/the painter lab/cgen5_dial0b/NEW0.npz'); S=F.table(P); b=F.BAND['PHerc0814']
for fm in (.5,.45,.4,.35,.3,.25,.2,.15,.1):
    T,R=F.fit(S,g,0.,2.,b,(fm,2.45),np.random.default_rng(3804),True); ok=np.flatnonzero(T[:,0]>=.95); j=int(ok[0]) if len(ok) else int(T[:,0].argmax()); print(f'lowest factor {fm:.2f}: lo {F.G[j]:.2f}, {"MET" if len(ok) else "not met"} {T[j,0]:.2f} (FLOOR {T[j,1]:.2f}, BOTTOM {T[j,2]:.2f}) P5 {T[j,4]:.2f} P10 {T[j,5]:.2f} P90 {T[j,7]:.2f}')

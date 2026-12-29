"""trait7b.py: the open half only: FOUND AGAIN of every friend and stroke beside the net's own answer there; does it part strokes from friends; and is it the depth of the body or the spot's size that does it?"""
import sys; sys.argv=['x','none']; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,trait7 as T,form3 as F,form4 as A; H=T.H
z=np.load(f'{H}/big/TRAIT_open.npz'); p,k,m=z['p'],z['k'],z['m']; K_,ex=T.guess(); v=np.array([T.found(p[i],m[i],K_)[0] for i in range(len(p))]); g=A.lo(np.load(f'{H}/big/SCAN4_ANE.npz')['p']); at=np.load(f'{H}/big/SCAN4_AT.npz')['at']; pos={(int(a[1]),int(a[2])-16,int(a[3])-16):i for i,a in enumerate(at)}; y=np.load(F.FI_); D=np.load(F.FO)['a'][:,F.ARMS.index('D')]; ps={(int(a[1]),int(a[2]),int(a[3])):j for j,a in enumerate(y['at'])}; ans=np.zeros(len(k)); num=np.full(len(k),-1)
for i,q in enumerate(k):
    key=tuple(int(x) for x in q[1:4]); c=m[i][32:128,32:128]
    if q[0]==2: num[i]=ps[key]; ans[i]=D[num[i]][c].mean()
    else: num[i]=pos[key]; ans[i]=g[num[i]][c].mean()
for c,n in ((2,'strokes'),(1,'friends')): s=np.flatnonzero(k[:,0]==c); print(n+' (number: found again, net):',', '.join(f'{num[i]}: {v[i]:.2f}, {ans[i]:+.2f}' for i in s[np.argsort(-ans[s])]))
q=k[:,0]==0; f=k[:,0]==1; s=k[:,0]==2; print('quiet higher than friend %.2f; stroke higher than friend %.2f (strokes the net likes, over -.5: %.2f of %d); quiet higher than stroke %.2f'%(T.auc(v[f],v[q]),T.auc(v[f],v[s]),T.auc(v[f],v[s&(ans>-.5)]),(s&(ans>-.5)).sum(),T.auc(v[s],v[q])))
from scipy.stats import spearmanr; print('found again against the net\'s answer: over quiet and friends %.2f, inside friends %.2f, inside strokes %.2f, inside quiet %.2f'%tuple(spearmanr(v[a],ans[a])[0] for a in (q|f,f,s,q))); print('and against the size of the spot, quiet: %.2f'%spearmanr(v[q],k[q,4])[0])

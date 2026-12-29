"""bare21.py : a look, no word: the test page's shares without the five hosts that miss the rule's own bareness bar at their TRUE place (a reader, 25 Dec 16:49: places 6, 9, 10, 18, 20; no labelled ink in any crop, but more unsure px than the list allowed)"""
import sys; sys.argv=['x','none']; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,form4 as A,choose10 as C0,sheet21 as S
H=S.H; k=np.load(f'{H}/big/S21_AT.npz')['k']; g=A.lo(np.load(f'{H}/big/S21_ANE.npz')['p']); Ms,_,_=C0.outlines(); w=k[k[:,3]==-1,1]; keep=~np.isin(w,(6,9,10,18,20)); f=lambda q:f'{q[0]:+.2f} [{q[1]:+.2f}, {q[2]:+.2f}]'
for less in (False,True):
    a=np.array([C0.seen(g[x],Ms[k[x,2]],less) for x in range(len(k))]); u=C0.unit(less)[0]; T=a[k[:,3]==-1]; q=lambda n:(a[k[:,3]==n]-T)/u; print('INSIDE LESS OUTSIDE' if less else 'INSIDE THE OUTLINE',f'{len(np.unique(w))} windows | {len(np.unique(w[keep]))} without the five')
    for n in (0,6,14,15,2,3,1,9): print(f'  {S.ARMS[n]:56s} {f(C0.boot(q(n),w))} | {f(C0.boot(q(n)[keep],w[keep]))}')

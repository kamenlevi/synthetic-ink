"""over21.py : the test page's answers in plain terms (read already, no word hangs on it): in how many of the 40 places does the net's mean inside the outline pass even odds, arm by arm; beside them last night's real strokes in their own place"""
import sys; sys.argv=['x','none']; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,form3 as F,form4 as A,choose10 as C0,sheet21 as S
H=F.H; k=np.load(f'{H}/big/S21_AT.npz')['k']; g=A.lo(np.load(f'{H}/big/S21_ANE.npz')['p']); Ms,_,big=C0.outlines(); a=np.array([C0.seen(g[x],Ms[k[x,2]],False) for x in range(len(k))])
for n,t in S.ARMS.items(): y=a[k[:,3]==n]; print(f'{t:56s} mean {y.mean():+.2f}  over even odds {(y>0).sum():2d} of {len(y)}   loudest {y.max():+.2f}')
A3=np.load(F.FO)['a']; y=np.array([C0.seen(A3[o,0],Ms[o],False) for o in big]); print(f'real strokes in their own place ({len(y)}): mean {y.mean():+.2f}, over even odds {(y>0).sum()} of {len(y)}')

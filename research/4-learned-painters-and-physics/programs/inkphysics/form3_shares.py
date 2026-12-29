"""form3_shares.py: every arm of the test page as a share of real ink's answer (D - T), from the stored answers; and which places carry the real pattern."""
import sys; sys.argv=['x','none']; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,form3 as F
z=np.load(F.FI_); A=np.load(F.FO)['a']; m=[F.er(q)[32:128,32:128] for q in z['m']]; G=np.array([[A[j,k][m[j]].mean() for k in range(len(F.ARMS))] for j in range(len(A))]); d=dict(zip(F.ARMS,G.T)); J=np.random.default_rng(1).integers(0,len(G),(4000,len(G))); e=d['D']-d['T']
sh=lambda n:(n.mean()/e.mean(),*np.percentile(n[J].mean(1)/e[J].mean(1),(2.5,97.5)))
for a,b in (('RF','BF'),('RF','T'),('SI','SB'),('SX','SB'),('RS','BS'),('BF','T'),('SB','T'),('BS','T'),('TS','T'),('TW','T')): print(f'{a} - {b}: %+.3f [%+.3f, %+.3f]'%sh(d[a]-d[b]))
r=(d['RF']-d['BF'])/e; print('by place RF - BF over D - T:',' '.join(f'{j}:{x:+.2f}' for j,x in enumerate(r))); print('px inside',[int(q.sum()) for q in m])

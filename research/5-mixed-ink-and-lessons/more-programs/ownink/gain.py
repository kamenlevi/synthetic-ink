"""gain.py N SEEDS: strokes in place PLUS their moved copies, less the same strokes in place alone; and moved alone; mean of draws on the same judge's crops"""
import numpy as np, sys
O='LABS/ownink/out/lin_'; g=lambda k:np.load(O+k+'_a.npy'); r=np.random.default_rng(1); n=sys.argv[1]; S=sys.argv[2].split(',')
for nm,a in (('place+moved less place','place_x_{0}_{1}+made_wide_{0}_{1}-own'),('moved alone less place','made_wide_{0}_{1}-own')):
    D=[g(a.format(n,s))-g(f'place_x_{n}_{s}') for s in S]; x=np.nanmean(D,0); x=x[np.isfinite(x)]; m=[x[r.integers(0,len(x),len(x))].mean() for _ in range(2000)]; print(n,nm,f'{x.mean():+.3f} [{np.percentile(m,2.5):+.3f}, {np.percentile(m,97.5):+.3f}] by draw',[round(float(np.nanmean(d)),3) for d in D])

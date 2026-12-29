"""gaps4_sign.py: which way round is the HEIGHT ruler of gaps3.py? Bare boxes of the 27 patches only, no inked box is read."""
import sys,json,os; sys.argv=['x','none']; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,gaps3 as G,mach as M
T=0
for l in [l for f in ('out/FIRST12.json','out/MORE16.json') for l in json.load(open(f'{G.H}/{f}')) if os.path.exists(f'{G.CA}/{os.path.basename(M.pf(l))}')]:
    z=np.load(f'{G.CA}/{os.path.basename(M.pf(l))}'); k,S=G.boxes(z['V'].astype('f4')/2,z['top'],z['bot'],z['lab']); T=T+S[k==0].sum(0)
print('bare papyrus: TIE %+.3f, STRIPES %+.3f, HEIGHT %+.3f'%tuple(G.rul(T)))

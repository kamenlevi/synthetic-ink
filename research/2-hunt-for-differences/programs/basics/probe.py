"""probe only: API shapes, no statistic printed"""
import os, sys, json, argparse, time
for v in ('OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[v]='4'
os.environ.setdefault('LE_DIALS', 'LABS/first_painters/data/teach/dials')
NX='LABS/first_painters/code/proxy4/next'; sys.path.insert(0, NX)
import numpy as np, cv2; cv2.setNumThreads(2)
import train3arms11 as Q
F='LABS/first_painters/'
a=argparse.Namespace(pack=f'{F}/data/cgen5/pack', split=f'{F}/data/a3speed/kit_real_v3/SPLIT3.json', ink='DISK/prizes_renders/the painter lab/a3main')
t=time.time(); cg5, px, a2, run = Q.A.frozen(); Q.stem3.add(px, a2); S=json.load(open(a.split))
D, TU, W, src, ink = Q.T3.world(a, px, a2, '0B', 512, S, True); print('world', time.time()-t, flush=True)
print('ink attrs', [k for k in vars(ink)][:40]); print('I shape', ink.I.shape, 'lab', type(ink.lab), np.asarray(ink.lab[0]).shape, np.unique(np.asarray(ink.lab[0])))
print('px.TR', px.TR, 'NL', px.NL, 'HW', px.HW, 'MIN', Q.L.MIN)
seed=Q.M.ts('0B',512); Q.MODE='X'; Q.LOG=[]
pl=Q.swapped(Q.L.pool0('S', a2, px, D, TU, W, '0B', 512, src, ink), ink, px, seed)
print('pool attrs', [k for k in vars(pl)][:40]); w0=list(pl.v.keys())[0] if hasattr(pl.v,'keys') else 0
print('lab vals', np.unique(np.asarray(pl.lab[w0])), 'st', pl.st[w0])
t=time.time(); o=pl.duo(np.random.default_rng([seed,8686,0,0])); print('duo', time.time()-t, [np.asarray(x).shape if hasattr(x,'shape') else x for x in o], o[0].dtype)
print('LOG keys', list(Q.LOG[0].keys()))
real=Q.T3.pool('RP', a2, px, D, TU, W, '0B', 512, src, None); mix=Q.X.Mix(real, pl, seed); t=time.time(); X,Y=mix.at(0); print('mix.at', time.time()-t, X.shape, X.dtype, Y.shape, np.unique(Y))

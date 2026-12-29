import sys; sys.path.insert(0,'.'); import acount as A, numpy as np, os
os.makedirs('teach/t', exist_ok=True); r=np.random.default_rng(0)
for s,n in (('learn',44),('judge',79)):
    W=np.repeat(np.arange(n),12); wb=r.normal(.55,.05,n); 
    for d in range(1,7):
        e=lambda m,sd=.02: wb[W]+np.repeat(r.normal(m,sd,n),12)+r.normal(0,.03,len(W)); o={k:e(v) for k,v in dict(alone=0,real=.016,raw=.0,grey=0,grain=0,all=.015,shape=0,shape2=0,none=0).items()}; o|={k+':bare':e(0) for k in ('real',)+A.ARMS}; np.savez(f'teach/t/{s}_{d}_x.npz',W=W,**o)
A.word('x','teach/t')

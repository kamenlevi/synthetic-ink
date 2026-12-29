"""ask211.py READER FOOD .. : mean answer of a stored reader (starts 1 to 3) on ink and bare of PLACE_A's own crops and of the named foods, 45 windows each; and how well each food's ink stands off HOME's bare papyrus and home's ink off the food's bare. No judge."""
import os,sys; os.environ.update(OMP_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1'); import numpy as np,torch,torch.nn as nn,torch.nn.functional as F; from scipy.stats import rankdata; torch.set_num_threads(1); f4=np.float32; D='LABS/sameink/'; R=D+'run/'; s=open(D+'ink211/reader211.py').read(); exec(s[s.index('class DC'):s.index('def vary')]); n=sys.argv[1]; r=np.random.default_rng(5); H=None
auc=lambda a,b:(lambda q:(q[:len(a)].sum()-len(a)*(len(a)+1)/2)/len(a)/len(b))(rankdata(np.r_[a,b])); M=[]
for k in (1,2,3): m=N(); m.load_state_dict(torch.load(f'{R}W211_{n}_{k}.pt',weights_only=True)); M.append(m.eval())
for J in ['own_PLACE_A']+sys.argv[2:]:
    z=np.load(f'{R}R211_{J}.npz'); i=np.sort(r.permutation(len(z['x']))[:45]); x,y=z['x'][i],z['y'][i]
    with torch.no_grad(): p=np.mean([np.concatenate([m(prep(x[a:a+4])).numpy() for a in range(0,len(x),4)]) for m in M],0)
    a,b=p[y==1][::7],p[y==0][::7]; H=(a,b) if H is None else H; print(f'{n:7s} on {J:11s} ink {a.mean():+.2f} bare {b.mean():+.2f} | itself {auc(a,b):.3f} | its ink, home bare {auc(a,H[1]):.3f} | home ink, its bare {auc(H[0],b):.3f}',flush=True)

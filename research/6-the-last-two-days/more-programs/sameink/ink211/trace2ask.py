import os,glob,sys; os.environ.update(OMP_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1'); import numpy as np,torch,torch.nn as nn,torch.nn.functional as F; torch.set_num_threads(1); f4=np.float32; D='LABS/sameink/'; R=D+'run/'; s=open(D+'ink211/reader211.py').read(); exec(s[s.index('class DC'):s.index('def vary')]); Z=[np.load(f) for f in sorted(glob.glob(R+'trace2_[0-9].npz'))]; y,y2=(np.concatenate([z[k] for z in Z]) for k in ('y','y2')); n=sys.argv[1]; A={}
M=[]
for k in (1,2,3): m=N(); m.load_state_dict(torch.load(f'{R}W211_{n}_{k}.pt',weights_only=True)); M.append(m.eval())
for k in ('0','F','f1','f2','f3','S'):
    x=np.concatenate([z['w'+k] for z in Z])
    with torch.no_grad(): A[k]=np.mean([np.concatenate([m(prep(x[a:a+4])).numpy() for a in range(0,len(x),4)]) for m in M],0)
e=lambda v:f'{np.mean(v):+.2f} ({np.std(v)/len(v)**.5:.2f})'; q=lambda a,Y:np.array([v[w].mean() if w.sum()>60 else np.nan for v,w in zip(a,Y)]); d=lambda k,Y:(lambda v:v[~np.isnan(v)])(q(A[k],Y)-q(A['0'],Y)); print(n,len(y),'pieces | at home',e(q(A['0'],y)),'| moved, the change:',{k:e(d(k,y)) for k in ('F','f1','f2','f3')},'| half of it, sewn to another',e(d('S',y2)),'against the same half unsewn',e(d('F',y2)))

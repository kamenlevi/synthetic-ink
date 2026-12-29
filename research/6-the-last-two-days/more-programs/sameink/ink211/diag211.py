"""diag211.py NAME : what a stored small reader has learned, asked on PLACE_A's own material alone (no judge): the mean of starts 1 to 3 on real strokes at home, on made windows of the second recipe that were NOT among the 90, on the first recipe's. Explains, proves nothing."""
import os,sys; os.environ['OMP_NUM_THREADS']='1'; os.environ['VECLIB_MAXIMUM_THREADS']='1'; import numpy as np,torch,torch.nn as nn,torch.nn.functional as F; from scipy.stats import rankdata; torch.set_num_threads(1); f4=np.float32; D='LABS/sameink/'; R=D+'run/'; s=open(D+'ink211/reader211.py').read(); exec(s[s.index('class DC'):s.index('def vary')]); n=sys.argv[1]
auc=lambda a,b:(lambda q:(q[:len(a)].sum()-len(a)*(len(a)+1)/2)/len(a)/len(b))(rankdata(np.r_[a,b])); r=np.random.default_rng(5); took=set(np.random.default_rng(7).choice(264,90,False).tolist()); M=[]
for k in (1,2,3): m=N(); m.load_state_dict(torch.load(f'{R}W211_{n}_{k}.pt',weights_only=True)); M.append(m.eval())
for J in ('own_PLACE_A','syn_PLACE_A','made_PLACE_A'):
    z=np.load(f'{R}R211_{J}.npz'); i=np.array([a for a in range(len(z['x'])) if J!='syn_PLACE_A' or a not in took]); i=np.sort(r.permutation(i)[:60]); x,y=z['x'][i],z['y'][i]
    with torch.no_grad(): p=np.mean([np.concatenate([m(prep(x[a:a+4])).numpy() for a in range(0,len(x),4)]) for m in M],0)
    w=p-np.array([p[a][y[a]!=255].mean() for a in range(len(p))])[:,None,None]; print(f'{n:7s} asked on {J:9s} {auc(p[y==1][::7],p[y==0][::7]):.3f} inside windows {auc(w[y==1][::7],w[y==0][::7]):.3f}',flush=True)

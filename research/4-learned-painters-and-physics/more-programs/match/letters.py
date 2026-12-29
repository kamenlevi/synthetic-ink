""""""
import sys; sys.path.insert(0,'LABS/match/code'); from base import *; import glob; from read_clear import Boot
s,tag=sys.argv[1:3]; p=[np.load(f) for f in sorted(glob.glob(f'{HERE}/out/M{tag}_{s}_*.npz'))]; Z={k:np.concatenate([q[k] for q in p]) for k in ('fine','mean','place')}; f=.5*np.log(Z['fine'][:,:,0,8:13].mean(-1)); b=Z['mean'][:,:,0,8:13].mean(-1); _,pl=np.unique(Z['place'],return_inverse=True); P=pl.max()+1; g=np.random.default_rng(2); W=[np.bincount(g.integers(0,P,P),minlength=P)[pl].astype(float) for _ in range(1000)]
sd=lambda a,w:np.sqrt((w*(a-(w*a).sum()/w.sum())**2).sum()/w.sum())
for nm,v in (('log FINE',f),('brightness',b)):
    o=np.ones(len(v)); print(s,nm,'SD over letters: bare %.3f | real %.3f | paint %.3f'%tuple(sd(v[:,j],o) for j in (1,0,4)),'| real - paint %.3f [%.3f, %.3f]'%((sd(v[:,0],o)-sd(v[:,4],o),)+tuple(np.quantile([sd(v[:,0],w)-sd(v[:,4],w) for w in W],[.025,.975]))))

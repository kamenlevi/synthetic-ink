"""how much may one letter's ink differ from the next? extra variance = var(letter - far) - var(near - far), places redrawn; log FINE and brightness, layers 8-12, four bare pairs"""
import sys; sys.path.insert(0,'LABS/match/code'); from base import *
for s in 'AB':
    o=np.load(f'{HERE}/out/ST_{s}.npz')['o']; S=Side(s); _,pl=np.unique(S.place,return_inverse=True); P=pl.max()+1; g=np.random.default_rng(1)
    for nm,v in (('log FINE',.5*np.log(o[:,:,1,8:13].mean(-1))),('brightness',o[:,:,0,8:13].mean(-1))):
        def ex(w):
            V=lambda a:(w*(a-(w*a).sum()/w.sum())**2).sum()/w.sum()
            return np.mean([V(v[:,0]-v[:,j]) for j in (1,2,3)])-np.mean([V(v[:,1]-v[:,2]),V(v[:,1]-v[:,3]),V(v[:,2]-v[:,3])])
        b=[ex(np.bincount(g.integers(0,P,P),minlength=P)[pl].astype(float)) for _ in range(1000)]; e=ex(np.ones(len(v))); u=np.quantile(b,.975); print(s,nm,'extra variance %.3f [%.3f, %.3f]'%(e,np.quantile(b,.025),u),'-> ink spread at most',np.sqrt(max(u,0)).round(3))

"""What is the pattern that clear ink adds? If ink only turned the papyrus up, the added power would have the papyrus's own links between layers, spectrum and direction. Compared here: host's own values against those of the ADDED part (letter - near, power averaged over letters after dividing each letter by its far spots' FINE power)."""
import sys; sys.path.insert(0,'LABS/match/code'); from base import *; import glob
np.set_printoptions(linewidth=200,precision=3,suppress=True)
def ld(s):
    f=sorted(glob.glob(f'{FINE}/out/C_{s}_*.npz')); f=f if len(f)==3 else sorted(glob.glob(f'{HERE}/out/M1_{s}_*.npz')); p=[np.load(q) for q in f]; print(s,[q.split('/')[-1] for q in f]); return {k:np.concatenate([q[k] for q in p]) for k in ('cov','covm','fine','band','J','acf','sdfine','sdmid','sdmean','place')}
def main():
  for s in 'AB':
    Z=ld(s); n=len(Z['cov']); nr=1/Z['fine'][:,2:4,0,6:13].mean((1,2)); g=np.random.default_rng(0); _,pl=np.unique(Z['place'],return_inverse=True); P=pl.max()+1; Wt=np.stack([np.ones(P)]+[np.bincount(g.integers(0,P,P),minlength=P) for _ in range(300)])[:,pl]
    def agg(v): return np.tensordot(Wt,v*nr.reshape((n,)+(1,)*(v.ndim-1)),1)/Wt.sum(1).reshape((-1,)+(1,)*(v.ndim-1))
    ci=lambda b:f'{b[0]:+.2f} [{np.quantile(b[1:],.025):+.2f}, {np.quantile(b[1:],.975):+.2f}]'
    for nm in ('cov','covm'):
        L,H=agg(Z[nm][:,0]),agg(Z[nm][:,1:4].mean(1)); E=L-H; r=np.arange(8,14)
        print(s,nm,'added power share, layers 8-13',ci(np.trace(E[:,8:14,8:14],axis1=1,axis2=2)/np.trace(H[:,8:14,8:14],axis1=1,axis2=2)))
        for lag in (1,2,3,4,6): f=lambda C:np.stack([C[:,l,l-lag] for l in r],-1).sum(-1)/np.sqrt(np.stack([C[:,l,l]*np.maximum(C[:,l-lag,l-lag],1e-3) for l in r],-1)).sum(-1); print('   lag',lag,'link: papyrus',ci(f(H)),'| added part',ci(f(E)))
    B0,B1=agg(Z['band'][:,1:4].mean(1))[:,:,8:13].mean(-1),agg(Z['band'][:,0])[:,:,8:13].mean(-1); print(s,'share of each band: papyrus',(B0/B0.sum(1,keepdims=True))[0]); q=(B1-B0)[:,:4]; print('   added part (first 4 bands)',(q/q.sum(1,keepdims=True))[0],' papyrus same',(B0[:,:4]/B0[:,:4].sum(1,keepdims=True))[0])
    A=Z['acf'][:,:,:,:,8:13].mean((3,4)); L,H=agg(A[:,0]),agg(A[:,1:4].mean(1)); f0,f1=agg(Z['fine'][:,1:4,0,8:13].mean((1,2))),agg(Z['fine'][:,0,0,8:13].mean(1))
    for i,l in enumerate((1,2,3,4)): print('   acf',l,'px: papyrus',ci(H[:,i]/f0),'| added part',ci((L-H)[:,i]/(f1-f0)))
main()

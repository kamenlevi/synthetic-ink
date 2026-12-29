""""""
import sys; sys.path.insert(0,'LABS/match/code'); from base import *; import warnings; warnings.simplefilter('ignore'); from read_clear import Boot
s=sys.argv[1]; S=Side(s); E=[-99,-26,-20,-16,-12,-9,-6,-4,-2,0,4,7,11]; I=np.arange(S.n)[int(sys.argv[2])::2]; O=np.full((len(I),3,len(E)-1,2),np.nan)
for n,i in enumerate(I):
    X=S.x(i); q=np.where(BOX,S.sd[i],999.); b=[(q>E[j])&(q<=E[j+1])&((q<=0)|~S.bad[i]) for j in range(len(E)-1)]
    for a in range(3):
        x=np.moveaxis(X[a,8:13],0,-1).astype(np.float32); f=(x-G(x,2.))**2
        for j,m in enumerate(b):
            if m.sum()>=30: O[n,a,j]=.5*np.log(f[m].mean()+1e-3),x[m].mean()
np.save(f'{HERE}/out/DEEP_{s}_{sys.argv[2]}.npy',O); d=O[:,0]-O[:,1:3].mean(1); B=Boot(S.place[I]); print(s,'px inside: fine, brightness'); [print('  %4d..%3d n %3d  %+.3f [%+.3f, %+.3f]   %+.1f [%+.1f, %+.1f]'%((E[j],E[j+1],np.isfinite(d[:,j,0]).sum())+B(d[:,j,0])[:3]+B(d[:,j,1])[:3])) for j in range(len(E)-1) if np.isfinite(d[:,j,0]).sum()>20]

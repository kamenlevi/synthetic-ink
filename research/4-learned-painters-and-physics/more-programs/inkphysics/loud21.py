"""loud21.py: ONLY COUNTS AGAIN, no rule: how many marks of each kind, and false marks with three real partners as loud and as large, do the stored numbers hold under other fair definitions? T = quantile of real inked cells' answers; quiet cells asked round a mark; least size."""
import sys; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,mark20 as M20,json,bench as BE,judge5 as J
WD=json.load(open(f'{J.H}/out/WIND.json')); BE.wind=lambda s:WD[s]; D=J.load('0139',''); G,kind,grp,name,cel,wind=(D[k] for k in ('G','kind','grp','name','cel','wind')); tw=np.isin(name,('twin','mbare')); k=(kind=='real')|tw; C=np.where((kind=='real')[:,None],cel,2)[k]; G=G[k]; w=wind[k]; ink=G[C==1]; R0=np.zeros((len(G),36,1),np.float32); from scipy import ndimage as ndi
print('crops',len(G))
for q in (.25,.10,.05):
    T=float(np.quantile(ink,q))
    for quiet in (8,5):
        o=[]
        for i in range(len(G)):
            g=G[i].reshape(6,6); c=C[i].reshape(6,6); z=g<T
            if z.sum()<quiet: continue
            l,n=ndi.label(~z,np.ones((3,3)))
            for a in range(1,n+1):
                m=l==a
                if m.sum()<3: continue
                r=(c[m]==1).mean(); clean=(c[m]==2).all() and (c[ndi.binary_dilation(m,np.ones((3,3)))]==2).all(); o.append((1 if r>=.6 else 0 if clean else -1,g[m].mean(),m.sum(),w[i],i))
        o=np.array(o); F,Rl=o[o[:,0]==0],o[o[:,0]==1]; s=.3*o[o[:,0]>=0,1].std(); p=[((np.abs(Rl[:,1]-f[1])<=s)&(Rl[:,2]<=1.6*f[2])&(Rl[:,2]>=f[2]/1.6)).sum()>=3 for f in F]; print(f'T = {q:.0%} quantile ({T:+.2f}), quiet cells {quiet}: real {len(Rl)}, false {len(F)}, unclear {int((o[:,0]<0).sum())}; false with partners {sum(p)} on {len(set(F[np.array(p),3].tolist())) if sum(p) else 0} windings, of them in bare crops far from letters {int(sum(1 for f,x in zip(F,p) if x and f[4]>=(kind[k]=="real").sum()))}',flush=True)

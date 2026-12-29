"""lab ink139 core0500.py: geometry only. The 13 small 'wrap' pieces of 0500P2 curl round one line (axis fit by height, 3 slices). On which side of that line does each of the 46 pieces lie, measured along its own n (the way its layers run)? positive = the core lies further along the layers = layers run inward, as in 0139."""
import sys; sys.argv=['x','none']; exec(open('LABS/ink139/code/curve0500.py').read().split('\nwith TP(8)')[0].replace("PART=sys.argv[1]","PART='all'")); T=[s for s in S if s['sample']=='PHerc0500P2']
with TP(8) as ex:
    for s,e,M in ex.map(one,T):
        x,_,_,n=geo(M); i=np.random.default_rng(0).permutation(len(x))[:3000]; G[s['seg']]=(x[i],n[i])
wr=[s['seg'] for s in T if 'wrap' in s['long']]; X=np.concatenate([G[k][0] for k in wr]); N=np.concatenate([G[k][1] for k in wr]); e=np.percentile(X[:,2],(0,33,67,100)); P=[]
for a,b in zip(e[:-1],e[1:]):
    G['_']=[X[(X[:,2]>=a)&(X[:,2]<=b)],N[(X[:,2]>=a)&(X[:,2]<=b)]]; r=axis(['_']); P.append(((a+b)/2,*r[0])); print('height %.0f..%.0f: axis'%(a,b),r)
P=np.array(P); line=lambda z: np.stack([np.interp(z,P[:,0],P[:,j]) for j in (1,2)],-1); print('wraps lie at height',e.round(0))
for s in T:
    x,n=G[s['seg']]; m=(x[:,2]>e[0])&(x[:,2]<e[3]); d=line(x[:,2])-x[:,:2]; u=n[:,:2]/np.linalg.norm(n[:,:2],axis=1,keepdims=True); h=(d*u).sum(1); sd=np.linalg.norm(d-h[:,None]*u,axis=1); near=m&(sd<800); f=lambda q: '      -      ' if q.sum()<30 else f'{np.median(h[q]):+5.0f} px, inward {100*(h[q]>0).mean():3.0f} % of {int(q.sum()):4d}'
    print(s['seg'],s['long'][15:42].ljust(28),'same heights, within 800 px sideways:',f(near),'| whole piece:',f(np.ones(len(x),bool)),'| x %d..%d y %d..%d'%(*np.percentile(x[:,0],(5,95)),*np.percentile(x[:,1],(5,95))))

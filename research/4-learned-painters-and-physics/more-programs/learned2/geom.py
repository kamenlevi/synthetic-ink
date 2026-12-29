"""geometry only: how much room is there for the arms? no reader, no texture value"""
import sys,json,numpy as np
sys.path.insert(0,'LABS/learned/code'); import train as T, proof as P
X,M=T.load('B'); pk=np.random.default_rng(850900).permutation(P.picked(M))[:200]
sd=M['sd'][pk]; K=M['K'][pk]; print('letters',len(pk),'places',len(set(M['place'][pk])),'windows',len(set(M['win'][pk])))
print('area',np.percentile(M['area'][pk],[10,50,90]),'half width (max depth inside, px)',np.percentile([-s.min() for s in sd],[10,50,90]))
yx=M['yx'][pk]; print('dist letter-bare centre',np.percentile(np.hypot(*(yx[:,0]-yx[:,2]).T),[10,50,90]))
print('share of K px deeper than 4 px inside',np.mean([(s<-4).sum()/(s<=0).sum() for s in sd]))

"""home139.py: where the frozen finder puts the papyrus on public 0139 at home, in the net's 16 layers (all 28 layers seen, first layer 6; every window of 96 px, 48 places; range by whole segments)"""
import depth as D, numpy as np, glob
A=[];S=[]
for f in sorted(glob.glob(f'{D.H}/pub/P139_??.npz')):
    V,k=D.load(f); d,s,_,_,ok=D.windows(D.find(V,k,13.5)); g=(ok>.8)&(s>.5); A.append(d[g]-6); S.append(str(np.load(f)['seg']))
x=np.concatenate(A); u=sorted(set(S)); by=[np.concatenate([a for a,q in zip(A,S) if q==t]) for t in u]; g=np.random.default_rng(3); b=[np.median(np.concatenate([by[i] for i in g.integers(0,len(u),len(u))])) for _ in range(2000)]
print(len(x),'sure windows,',len(u),'segments | depth in the 16: middle',np.median(x),'95 % range',np.percentile(b,[2.5,97.5]),'mean',round(x.mean(),2),'| 5,25,75,95:',np.percentile(x,[5,25,75,95]),'| so on 0211 (today first layer 3.5) home is index',np.median(x)+3.5,'of the 23')

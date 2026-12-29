import sys; sys.argv=['x','none']; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,json,collections,patch as P
H=P.H; W=json.load(open(f'{H}/out/OPEN_WINDOWS.json')); WD=json.load(open(f'{H}/out/WIND.json')); N=160; c1=collections.Counter(); c2=collections.Counter(); vals=collections.Counter(); area=[]
for i,w in enumerate(W):
    if WD.get(w[0]) not in {23,34,47,51,53}: continue
    L=np.asarray(P.label(w[5],w[6])); [vals.update({int(a):int(b)}) for a,b in zip(*np.unique(L,return_counts=True))]; q=L!=0; c=np.pad(np.cumsum(np.cumsum(q.astype(np.int32),0),1),((1,0),(1,0))); s=(c[N:,N:]-c[:-N,N:]-c[N:,:-N]+c[:-N,:-N])==0; c1[WD[w[0]]]+=1; c2[WD[w[0]]]+=bool(s.any()); area.append(round(float((L==1).mean()),2))
print('windows',dict(c1),'with a square of 160 px without any drawn ink',dict(c2),'label values',dict(vals)); print('share of ink a window: quarters',np.percentile(area,(0,25,50,75,100)))

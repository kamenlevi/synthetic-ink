from inkbase import *; import time, resource
t=time.time(); S,J=letters(); print('n',S.n,len(J),'tune',S.tune[J].sum(),'places',len(set(S.place[J])),C2.OUT,time.time()-t)
r=[]
for i in J[:20]:
    L,N,F,G=get(S,i); sd=S.sd[i]; k=(sd<=0)&BOX; r.append((k.sum(),(sd<=0).sum(),-sd.min(),L.shape,S.st[S.win[i]]))
[print(*q) for q in r]; print(time.time()-t, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e9)

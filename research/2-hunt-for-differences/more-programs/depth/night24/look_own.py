import depth as D, numpy as np
F=D.places(0)[::3]; T=D.template(); g=np.random.default_rng(0); a=[];b=[];c=[];r1=[];r2=[]
rough=lambda P:(np.abs(np.diff(P,2,0)).mean(0)/(P.std(0)+1))
for f in F:
    V,k=D.load(f); P,n=D.cells(V,k); ok=n>.8; q=P[5:22],n
    G,S,A=D.like(q[0],T); a.append(S.max(0)[ok]); r1.append(rough(q[0])[ok])
    j=g.permutation(28)[:17]; G,S,A=D.like(P[j],T); b.append(S.max(0)[ok]); r2.append(rough(P[j])[ok])
for n,x in (('likeness real',a),('likeness shuffled',b),('roughness real',r1),('roughness shuffled',r2)): print(n,np.round(np.percentile(np.concatenate(x),[1,5,25,50,75,95,99]),2))

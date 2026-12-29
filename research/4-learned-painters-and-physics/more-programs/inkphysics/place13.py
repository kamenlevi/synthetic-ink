"""place13.py: IS THERE A 'PLACE' AT ALL? Stored numbers only (final net = softloss on 0139; epoch 9 on 0139 and Paris 4). (1) The same place, two kinds of made ink: do the net's answers go up together from place to place (rank correlation; 95 % by places)? If not, 'how strongly the net answers here' is noise. (2) Does the answer to made ink in a window tell how strongly the net answers to REAL ink in the same window (real inked less bare cells of its crops)? That alone would give a map of answers a meaning."""
import sys; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,json,judge5 as J,judge2 as J2; from scipy.stats import spearmanr
MP=json.load(open(f'{J.H}/out/MADE_PLACES.json')); r=np.random.default_rng(0)
def rc(a,b): k=len(a); s=spearmanr(a,b).statistic; B=[spearmanr(a[j],b[j]).statistic for j in r.integers(0,k,(1000,k))]; return f'{s:+.2f} [{np.nanpercentile(B,2.5):+.2f}, {np.nanpercentile(B,97.5):+.2f}] ({k})'
for lab,sc,tag in (('FINAL net, 0139','0139',''),('epoch 9, 0139','0139','e9'),('epoch 9, Paris 4','P4','e9')):
    D=J.load(sc,tag); kind,grp,name,cel,G,wind=(D[k] for k in ('kind','grp','name','cel','G','wind')); tw={int(g):i for i,g in enumerate(grp) if kind[i]=='made' and name[i]=='twin'}; A={}
    for i in np.flatnonzero((kind=='made')&(name!='twin')):
        o=cel[i]==1
        if o.any(): A.setdefault(name[i],{})[int(grp[i])]=float((G[i]-G[tw[int(grp[i])]])[o].mean())
    print(f'\n{lab}: answer to made ink, log odds, mean and spread over places: '+', '.join(f'{k} {np.mean(list(v.values())):+.2f} ({np.std(list(v.values())):.2f})' for k,v in A.items())); K=list(A)
    for a in range(len(K)):
        for b in range(a+1,len(K)): g=sorted(set(A[K[a]])&set(A[K[b]])); print(f'   {K[a]} with {K[b]}: {rc(np.array([A[K[a]][x] for x in g]),np.array([A[K[b]][x] for x in g]))}')
    if sc=='0139':
        real={}
        for i in np.flatnonzero(kind=='real'):
            if grp[i]<10000 and (cel[i]==1).any() and (cel[i]==2).any(): real.setdefault(int(grp[i]),[]).append(float(G[i][cel[i]==1].mean()-G[i][cel[i]==2].mean()))
        for k in K:
            p=[(v,np.mean(real[MP[g]])) for g,v in A[k].items() if MP[g] in real]
            if len(p)>12: p=np.array(p); print(f'   REAL ink in the same window with made {k}: {rc(p[:,0],p[:,1])}')
        t=[(np.median(G[tw[g]]),v) for g,v in A[K[0]].items()]; t=np.array(t); print(f'   (made {K[0]} with the bare place\'s own answer: {rc(t[:,0],t[:,1])})')

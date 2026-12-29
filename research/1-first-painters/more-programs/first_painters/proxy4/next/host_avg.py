import sys,pickle; sys.path.insert(0,'LABS/first_painters/code/proxy4/next'); import kit3 as K, numpy as np, host3 as H
d='DISK/prizes_renders/the painter lab/dials/cache'; T=K.load(d,'TUNE'); C=pickle.load(open('LABS/first_painters/data/teach/v3_host/v3/HOST3_TUNE.pkl','rb')); J=T['J']; R=T['REAL']; G=H.G; sdv=np.array([np.std([r[g] for r in R]) for g in G]); have=[k for k,c in enumerate(C) if sum(q['own'] for q in c)>=3]; g=lambda S:[S[k] for k in have]
pl=np.array([J[k]['place'] for k in have]); u,h=np.unique(pl,return_inverse=True); W=K.Q1.weights(np.array([J[k]['cls'] for k in have]),h,len(u))
def mean(L): return {n:float(np.nanmean([q['num'][n] for q in L])) for n in L[0]['num'] if np.ndim(L[0]['num'][n])==0}
def near(c,k,gs,n=5):
    a=np.array([R[k][x] for x in gs]); s=np.array([sdv[G.index(x)] for x in gs]); return sorted(c,key=lambda q:np.sum(((np.array([q['num'][x] for x in gs])-a)/s)**2))[:n]
tx=[x for x in G if 'layers' not in x]; S={'own window, all':lambda c,k:[q for q in c if q['own']],'elsewhere, all':lambda c,k:[q for q in c if not q['own']],'5 nearest, all 4':lambda c,k:near(c,k,G),'5 nearest, no layers':lambda c,k:near(c,k,tx),'5 nearest own, no lay':lambda c,k:near([q for q in c if q['own']],k,tx)}
V={'today':[T['BLANK'][k] for k in have]}|{n:[mean(f(C[k],k)) for k in have] for n,f in S.items()}; ks=[n for n in R[0] if np.ndim(R[0][n])==0 and n!=K.LAYOUT]; print(len(have),'letters, bare - real, averaged over each letter\'s spots'); print(' '*34,' | '.join(n[:21].ljust(21) for n in V))
for n in ks:
    o=[]; 
    for S_ in V.values(): a=np.array([s[n]-R[k][n] for s,k in zip(S_,have)]); ok=np.isfinite(a); w=W*ok; v=(w@np.where(ok,a,0))/w.sum(1); lo,hi=np.percentile(v[1:],[2.5,97.5]); o.append(f"{v[0]:+.3f} ±{(hi-lo)/2:.3f}{'*' if not lo<=0<=hi else ' '}")
    print(n[:34].ljust(34),' | '.join(x.ljust(21) for x in o))

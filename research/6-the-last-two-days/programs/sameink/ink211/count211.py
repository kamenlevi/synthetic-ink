"""count211.py : the test page 3.3, from the stored answers: small readers taught on one place's food, judged on the other place's real strokes at home; pieces drawn again 400 times. Every seventh px."""
import os,numpy as np; from scipy.stats import rankdata; R='LABS/sameink/run/'; r=np.random.default_rng(1)
def auc(a,b): q=rankdata(np.r_[a,b]); return (q[:len(a)].sum()-len(a)*(len(a)+1)/2)/len(a)/len(b)
for t,j in (('PLACE_A','PLACE_B'),('PLACE_B','PLACE_A')):
    z=np.load(R+f'F211_{j}_own.npz'); y,p,x=z['y'],z['piece'],z['x']; u=np.unique(p); by={q:np.flatnonzero(p==q) for q in u}; A={}
    for f in ('own','made','other'):
        if os.path.exists(R+f'P211_{t}_{f}_1.npy'): A[f]=np.load(R+f'P211_{t}_{f}_1.npy').astype(np.float32)
    for nm,l in (('greys, layers 0 to 6',slice(0,7)),('greys, layers 9 to 15',slice(9,16))): A[nm]=x[:,l].astype(np.float32).mean(1)
    s=lambda P,i,st=7:auc(np.concatenate([P[k][y[k]==1][::st] for k in i]),np.concatenate([P[k][y[k]==0][::st] for k in i])); al=np.arange(len(y)); D=[np.concatenate([by[q] for q in r.choice(u,len(u))]) for _ in range(200)]; B={k:np.array([s(P,i,61) for i in D]) for k,P in A.items()}; print(f'taught on {t}, judged on {j}: {len(y)} crops, {len(u)} pieces')
    for k,P in A.items(): v=s(P,al); v=max(v,1-v) if k.startswith('greys') else v; b=B[k]; b=b if b.mean()>.5 or not k.startswith('greys') else 1-b; print(f'   {k:22s} {v:.3f} [{np.percentile(b,2.5):.3f}, {np.percentile(b,97.5):.3f}]')
    for a,b in (('made','own'),('made','other'),('own','other')):
        if a in A and b in A: d=B[a]-B[b]; print(f'   {a} less {b}: {s(A[a],al)-s(A[b],al):+.3f} [{np.percentile(d,2.5):+.3f}, {np.percentile(d,97.5):+.3f}]')

"""count_final.py [MADE NAME] : the test rules, section 3. PLACE_B and PLACE_C in one pile, the mean of five starts, pieces drawn again 400 times; made less own, made less own varied; the word by the table; each place apart, inside windows, each start, own and made together without a word."""
import sys,os,numpy as np; from scipy.stats import rankdata; R='LABS/sameink/run/'; J=('own_PLACE_B','own_PLACE_C'); st=(1,2,3,4,5); r=np.random.default_rng(1)
def auc(a,b): q=rankdata(np.r_[a,b]); return (q[:len(a)].sum()-len(a)*(len(a)+1)/2)/len(a)/len(b)
Z=[np.load(R+f'R211_{j}.npz') for j in J]; y=np.concatenate([z['y'] for z in Z]); p=np.concatenate([[f'{j}:{q}' for q in z['piece']] for j,z in zip(J,Z)]); pl=np.concatenate([[j]*len(z['y']) for j,z in zip(J,Z)]); u=np.unique(p); by={q:np.flatnonzero(p==q) for q in u}; al=np.arange(len(y)); F={}
for f in ('own','ownv','made','both'):
    P=[[np.load(R+f'A211_F{f}_{j}_{s}.npy').astype(np.float32) for j in J] for s in st if all(os.path.exists(R+f'A211_F{f}_{j}_{s}.npy') for j in J)]
    if P: P=[np.concatenate(a) for a in P]; F[f]=(np.mean(P,0),P)
s=lambda P,i,k=7:auc(np.concatenate([P[a][y[a]==1][::k] for a in i]),np.concatenate([P[a][y[a]==0][::k] for a in i])); win=lambda P:P-np.array([P[a][y[a]!=255].mean() for a in al])[:,None,None]; D=[np.concatenate([by[q] for q in r.choice(u,len(u))]) for _ in range(400)]; B={k:np.array([s(P,i,61) for i in D]) for k,(P,_) in F.items()}; ci=lambda v:f'[{np.percentile(v,2.5):+.3f}, {np.percentile(v,97.5):+.3f}]'
print(len(y),'crops',len(u),'pieces')
for k,(P,Q) in F.items(): print(f'{k:5s} {s(P,al):.3f} {ci(B[k])} | PLACE_B {s(P,al[pl==J[0]]):.3f} | PLACE_C {s(P,al[pl==J[1]]):.3f} | inside windows {s(win(P),al):.3f} | starts',*(f'{s(q,al,21):.3f}' for q in Q))
if {'own','ownv','made'}<=set(F):
    d1,d2=B['made']-B['own'],B['made']-B['ownv']; g=lambda a,b:s(F[a][0],al)-s(F[b][0],al); print(f"made less own {g('made','own'):+.3f} {ci(d1)} | made less own varied {g('made','ownv'):+.3f} {ci(d2)}"); l1,h1=np.percentile(d1,[2.5,97.5]); l2,h2=np.percentile(d2,[2.5,97.5]); print('WORD:','MADE STROKES TEACH MORE THAN THE REAL ONES THEY COME FROM' if l1>0 and l2>0 else 'VARIATION TEACHES, NOT THE MADE INK' if l1>0 else 'THEY TEACH CLEARLY LESS' if h1<0 else 'NOT CLEARLY LESS, AT MOST .03' if l1>-.03 else 'NOT SHOWN')

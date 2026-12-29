"""count_teach.py : the test page's one count, from the stored answers (cut short: real 1-3, built 1, more 1). Judge drawn again by window, 400 times."""
import numpy as np; from scipy.stats import rankdata; D='LABS/sameink/run/'; y=np.load(D+'T_judge_0.npz')['y']
import sys; sys.path[:0]=['LABS/sameink']
Z=np.load('DISK/Prizes/SAMEINK/BANK_CLEAN/D.npz'); z={k:Z[k] for k in ('bank','roll','win')}; r=np.random.default_rng(2028); pick=lambda b,q,n:r.permutation(np.flatnonzero((z['bank']==b)&(z['roll']==q)))[:n]; J=np.r_[pick('kept','0139',400),pick('kept','0009B',64)]; w=np.array(['|'.join(str(z['win'][i]).split('|')[:2]) for i in J]); roll=z['roll'][J]; print('judge',len(J),'crops',len(set(w)),'windows')
A={}
for a,s in (('real',1),('real',2),('real',3),('built',1),('more',1)): A[a,s]=np.load(f'{D}P_{a}_{s}.npy').astype(np.float32)
def auc(P,i,st=9): a=np.concatenate([P[k][y[k]==1][::st] for k in i]); b=np.concatenate([P[k][y[k]==0][::st] for k in i]); q=rankdata(np.r_[a,b]); return (q[:len(a)].sum()-len(a)*(len(a)+1)/2)/len(a)/len(b)
al=np.arange(len(J))
for k,P in A.items(): print(k,'all',round(auc(P,al),4),'0139',round(auc(P,al[roll=='0139']),4),'0009B',round(auc(P,al[roll=='0009B']),4))
R=np.mean([A['real',s] for s in (1,2,3)],0); print('real, mean of three',round(auc(R,al),4)); u=np.unique(w); by={q:al[w==q] for q in u}; g=np.random.default_rng(1); d=[]
for _ in range(400): i=np.concatenate([by[q] for q in g.choice(u,len(u))]); d.append([auc(A['built',1],i,45),auc(A['real',1],i,45),auc(R,i,45),auc(A['more',1],i,45)])
d=np.array(d); f=lambda v:f'{np.mean(v):+.3f} [{np.percentile(v,2.5):+.3f}, {np.percentile(v,97.5):+.3f}]'
print('built 1 less .5',f(d[:,0]-.5),'| real 1 less .5',f(d[:,1]-.5),'| built 1 less real 1',f(d[:,0]-d[:,1]),'| more 1 less real 1',f(d[:,3]-d[:,1]))

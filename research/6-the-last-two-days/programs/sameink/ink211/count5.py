"""count5.py [BESIDE] : the test rules section 4, A9 section 2 point 3, A10 section 1 (sx, three windows a crop, is the main moved food; sw, one a crop, stands beside it without a word). Every judge place by itself (mean of three starts), then the mean of the three places weighted by their pieces; pieces drawn again INSIDE each place, 400 times; 98.3 % ranges; words by A4's table, MORE only as 'to be shown again'. auc, draws and thinning as in count_final.py."""
import sys,numpy as np; from scipy.stats import rankdata; R='LABS/sameink/run/'; PL=('PLACE_B','PLACE_C','PLACE_D'); FO=['own','ownv','sx']+(['sw'] if len(sys.argv)>1 else []); r=np.random.default_rng(1); q0,q1=.85,99.15
def auc(a,b): q=rankdata(np.r_[a,b]); return (q[:len(a)].sum()-len(a)*(len(a)+1)/2)/len(a)/len(b)
S={};B={};W={}
for J in PL:
    z=np.load(R+f'R211_own_{J}.npz'); y,p=z['y'],z['piece']; u=np.unique(p); by={q:np.flatnonzero(p==q) for q in u}; al=np.arange(len(y)); D=[np.concatenate([by[q] for q in r.choice(u,len(u))]) for _ in range(400)]; W[J]=len(u); s=lambda P,i,k=7:auc(np.concatenate([P[a][y[a]==1][::k] for a in i]),np.concatenate([P[a][y[a]==0][::k] for a in i]))
    for f in FO: Q=[np.load(R+f'A211_L{f}_{J}_own_{J}_{k}.npy').astype(np.float32) for k in (1,2,3)]; P=np.mean(Q,0); S[f,J]=s(P,al); B[f,J]=np.array([s(P,i,61) for i in D]); print(f'{J:6s} {f:5s} {S[f,J]:.3f} [{np.percentile(B[f,J],q0):.3f}, {np.percentile(B[f,J],q1):.3f}] | starts',*(f'{s(q,al,21):.3f}' for q in Q),flush=True)
w=np.array([W[J] for J in PL],float); w/=w.sum(); T={f:float(sum(a*S[f,J] for a,J in zip(w,PL))) for f in FO}; V={f:sum(a*B[f,J] for a,J in zip(w,PL)) for f in FO}; ci=lambda v:f'[{np.percentile(v,q0):+.3f}, {np.percentile(v,q1):+.3f}]'
print('pieces',W,'|',' | '.join(f'{f} {T[f]:.3f} {ci(V[f])}' for f in FO))
def word(k):
    d1,d2=V[k]-V['own'],V[k]-V['ownv']; l1,h1=np.percentile(d1,[q0,q1]); l2,h2=np.percentile(d2,[q0,q1]); print(f"{k} less own {T[k]-T['own']:+.3f} {ci(d1)} | {k} less own varied {T[k]-T['ownv']:+.3f} {ci(d2)}")
    return 'MADE STROKES TEACH MORE (to be shown again on ink no reader has seen)' if l1>0 and l2>0 else 'VARIATION TEACHES, NOT THE MADE INK' if l1>0 else 'NOT CLEARLY LESS (AT MOST .03)' if l1>-.03 and h1>=0 else 'CLEARLY LESS' if h1<0 else 'NOT SHOWN'
print('WORD:',word('sx')); 
if 'sw' in FO: print('BESIDE, no word:',word('sw'))
print('can the places judge (own varied wholly above .55):',{J:bool(np.percentile(B['ownv',J],q0)>.55) for J in PL})

"""barD.py STARTS : the test rules section 2. D = gap of the reader taught on our windows less gap of the reader taught at home; gap = (ink in our window less the same ink at home) less (bare in our window less the same bare at home); the same windows for both, each asked on the line it didn't learn from, both lines together. Reached within -.15 and +.15. Error: pieces drawn again."""
import sys,numpy as np; R='LABS/sameink/run/'; st=sys.argv[1]; G={}; pc=[]
for w in ('Tsf','Town'):
    g=[]
    for a,t in (('1','sf31'),('3','sf13')): z=[np.load(f'{R}gap_{w}{a}_{k}_{t}.npz') for k in st]; o=np.mean([q['o'] for q in z],0); g.append((o[:,0]-o[:,1])-(o[:,2]-o[:,3])); pc+=list(z[0]['piece']) if w=='Tsf' else []
    G[w]=np.concatenate(g); print({'Tsf':'taught on ours','Town':'taught at home'}[w],'gap',round(float(G[w].mean()),3),'| by line asked (3, 1):',[round(float(q.mean()),2) for q in g])
d=G['Tsf']-G['Town']; pc=np.array(pc); u=np.unique(pc); by={q:np.flatnonzero(pc==q) for q in u}; r=np.random.default_rng(0); b=[d[np.concatenate([by[q] for q in r.choice(u,len(u))])].mean() for _ in range(1000)]; print(f'D = {d.mean():+.3f}, its error {np.std(b):.3f} [{np.percentile(b,2.5):+.2f}, {np.percentile(b,97.5):+.2f}],',len(d),'windows',len(u),'pieces, starts',st,'->','REACHED' if abs(d.mean())<=.15 else 'NOT REACHED')

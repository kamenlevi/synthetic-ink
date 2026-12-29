"""cover9.py open | shut : THE TRAIT WITH A NAME, 'BRIGHT COVER' = z(grey at 1 px under the smooth face) less z(FOUND AGAIN), both z by the mean and spread of the QUIET bare spots of the OPEN half (fixed in out/COVER9.json). Two plain numbers, no net. How often does a FALSE friend, a TRUE loud spot, a real stroke stand above a quiet one? 'shut' = the one look, only under a filed rule (the test page.txt)."""
import sys,os,json; half=sys.argv[1]; sys.argv=['x','none']; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,trait7 as T; H=T.H
def pairs(S,k,w,seed=1,reps=4000):
    r=np.random.default_rng(seed); u=np.unique(w); by=[np.flatnonzero(w==x) for x in u]; J=[np.concatenate([by[i] for i in r.integers(0,len(u),len(u))]) for _ in range(reps)]; o={}
    for nm,a,b in (('FALSE above quiet',1,0),('TRUE above quiet',2,0),('TRUE above FALSE',2,1)):
        f=lambda j:T.auc(S[j][k[j]==b],S[j][k[j]==a]) if (k[j]==a).sum()>2 and (k[j]==b).sum()>2 else np.nan; q=np.nanpercentile([f(j) for j in J],(2.5,97.5)); v=T.auc(S[k==b],S[k==a]); o[nm]=(v,*map(float,q)); print(f'  {nm}: {v:.2f} [{q[0]:.2f}, {q[1]:.2f}]')
    return o
if __name__=='__main__':
    z=np.load(f'{H}/out/BATT_{half}_numbers.npz'); nm=list(z['names']); X,k=z['X'],z['k']; g,f=X[:,nm.index('grey at 1 px')],X[:,nm.index('FOUND AGAIN (the lead)')]; q=k[:,0]==0
    if half=='open': par=dict(g=[float(g[q].mean()),float(g[q].std(ddof=1))],f=[float(f[q].mean()),float(f[q].std(ddof=1))]); json.dump(par,open(f'{H}/out/COVER9.json','w'))
    else: assert os.path.exists(f'{H}/FILED_COVER_FILED.txt') and not os.path.exists(f'{H}/out/COVER9_shut.json'); par=json.load(open(f'{H}/out/COVER9.json'))
    a,b=(g-par['g'][0])/par['g'][1],(f-par['f'][0])/par['f'][1]; print(half,'half:',{n:int((k[:,0]==c).sum()) for c,n in ((0,'quiet'),(1,'FALSE'),(2,'TRUE'))},'windows',len(set(k[:,1])),'likeness of the two numbers on quiet spots %.2f'%np.corrcoef(a[q],b[q])[0,1]); O={}
    for n,S in (('BRIGHT COVER, both',a-b),('grey alone',a),('found again alone (low)',-b)): print(n); O[n]=pairs(S,k[:,0],k[:,1])
    if half=='shut': json.dump(O,open(f'{H}/out/COVER9_shut.json','w'))

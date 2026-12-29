"""trait7c.py open|shut : LOUD AND TRUE AGAINST LOUD AND FALSE. TRUE = spots of 900 px or more the winner's FINAL net calls ink (its stored answers on lab faint's crops, same cut as for the friends: smoothed 1.5 px, over -.2 log odds) of which 60 % or more is drawn ink; FALSE = the friends (2 % or less, 8 px off). Same windings, at most two TRUE a window. FOUND AGAIN as in trait7.py. 'open' = the windows of the open half; 'shut' only once, under a filed rule."""
import sys; half=sys.argv[1]; sys.argv=['x','none']; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,json,trait7 as T,form3 as F,form4 as A,patch as P,time; from scipy import ndimage as ndi
H=T.H; N=F.N; O=json.load(open(f'{H}/out/OPEN_WINDOWS.json')); WD=F.WD; key={('y139'+w[5],int(w[6])):i for i,w in enumerate(O)}; S,op=T.spots(); known={s[1] for s in S}; t=time.time()
rest=sorted(i for i,w in enumerate(O) if WD.get(w[0]) in F.NEVER and i not in known); rr=np.random.default_rng(99); more=set(int(x) for x in rr.permutation(rest)[:(len(rest)+1)//2]); mine=lambda w:((w in op) if w in known else (w in more))==(half=='open')
if half=='shut': import os; assert os.path.exists(f'{H}/FILED_COVER_FILED.txt'),'no rule filed'
v={p:np.load(f'{P.A}/y139{p}/v.npy',mmap_mode='r') for p in 'abcd'}; TT='DISK/Prizes/faint/'; C=[]
for a,mm in (('r1_a','r1_m'),('r3_a','r3_y139b_m'),('r3_a','r3_y139c_m')):
    z=np.load(TT+mm+'.npz'); pk='y139'+str(z['pack'])[-1]; Q=np.load(TT+a+'.npz')['p']; Q=Q[:322] if mm=='r3_y139b_m' else Q[322:] if mm=='r3_y139c_m' else Q
    for i in range(len(z['w'])):
        w=key.get((pk,int(z['w'][i])))
        if w is None or WD.get(O[w][0]) not in F.NEVER or not mine(w): continue
        g=A.lo(Q[i]); y,x=int(z['y'][i])-16,int(z['x'][i])-16
        if min(y,x)<0 or max(y,x)>1024-N: continue
        lb,c=ndi.label(ndi.gaussian_filter(g,1.5)>-.2)
        if not c: continue
        n=np.bincount(lb.ravel()); n[0]=0; k=int(n.argmax())
        if n[k]<900: continue
        L=np.asarray(P.label(O[w][5],O[w][6]))[y+32:y+128,x+32:x+128]; s=lb==k; C.append((w,y,x,s,float((L[s]==1).mean()),float(g[s].mean())))
r=np.random.default_rng(12); K_,ex=T.guess(); cnt={}; R=[]
for j in r.permutation(len(C)):
    w,y,x,s,ink,an=C[j]
    if ink<.6 or cnt.get(w,0)>=2: continue
    V=np.asarray(v[O[w][5]][O[w][6]][:,y:y+N,x:x+N])
    if V.shape!=(17,N,N): continue
    J=np.zeros((N,N),bool); J[32:128,32:128]=s; _,gd,p,_,_=F.flat(V); m=J&gd
    if m.sum()<max(500,.5*J.sum()): continue
    cnt[w]=cnt.get(w,0)+1; R.append((2,w,T.found(np.where(gd,p,0),m,K_)[0],an,int(m.sum())))
z=np.load(f'{H}/big/TRAIT_{half}.npz'); E=[(int(q[0]),int(q[1]),T.found(z['p'][i],z['m'][i],K_)[0],np.nan,int(q[4])) for i,q in enumerate(z['k']) if q[0]<2]; X=np.array(R+E,float); k,w,f=X[:,0],X[:,1],X[:,2]; print(f'{half} half: loud spots in stored answers {len(C)}, on drawn ink {sum(c[4]>=.6 for c in C)}; used: TRUE {len(R)} in {len({a[1] for a in R})} windows, FALSE {(k==1).sum()} in {len(set(w[k==1]))}, quiet {(k==0).sum()}; answers TRUE {np.mean([a[3] for a in R]):+.2f}  {time.time()-t:.0f}s')
T.compare(f,k,w,'FOUND AGAIN'); u=np.unique(w); by=[np.flatnonzero(w==q) for q in u]; r=np.random.default_rng(3); B=[]
for _ in range(4000):
    j=np.concatenate([by[i] for i in r.integers(0,len(u),len(u))]); a,b=f[j][k[j]==1],f[j][k[j]==2]
    if len(a)>2 and len(b)>2: B.append(T.auc(a,b))
print('TRUE HIGHER THAN FALSE in %.2f of pairs [%.2f, %.2f]'%(T.auc(f[k==1],f[k==2]),*np.percentile(B,(2.5,97.5)))); print('by size: TRUE',np.percentile(X[k==2,4],(25,50,75)).astype(int),'FALSE',np.percentile(X[k==1,4],(25,50,75)).astype(int)); np.savez(f'{H}/out/TRAIT7C_{half}.npz',X=X)

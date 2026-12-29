"""tell.py TAG : can a program that is trained for nothing else tell our strokes from real ones? Only the stroke itself and its rim are looked at. .5 = it can't.
 pairs: synth against real at home; paste (laid papyrus, no ink) against the same place untouched = the traces of laying alone. Judged on places it never saw (5 parts), three kinds of judges."""
import sys,json; sys.argv=[sys.argv[0]]+sys.argv[1:]; sys.path[:0]=['LABS/PUBLISH_DEC/work_painted-ink/v2/rerun']; import same as S,numpy as np,cv2; Q,G=S.Q,S.G; tag=sys.argv[1]
def feats(W,m):
    V=W; f=Q.face(np.concatenate([V,V[-1:]])); F,g,ok=Q.planes(np.concatenate([V,V[-1:]]),f); inn=cv2.distanceTransform(m.astype(np.uint8),cv2.DIST_L2,5); out=cv2.distanceTransform((~m).astype(np.uint8),cv2.DIST_L2,5); c=(inn>2)&ok; rim=((inn<=3)&m|(out<=3)&~m)&ok; ring=(out>6)&(out<=20)&ok; x=[]
    F=np.where(np.isfinite(F),F,np.nanmean(F)).astype(np.float32); lv=np.array([a[ring].mean() for a in F])
    for i,a in enumerate(F): b=a-lv[i]; x+=[b[c].mean(),b[c].std(),*(np.percentile(b[c],[5,95])-b[c].mean())]
    for i in range(3,11):
        a=F[i]; L=[a]+[G(a,s) for s in (.7,1.4,2.8,5.6)]
        for p,q in zip(L[:-1],L[1:]): d=(p-q)**2; x+=[np.log(d[c].mean()+.1)-np.log(d[ring].mean()+.1),np.log(d[rim].mean()+.1)-np.log((d[c].mean()+d[ring].mean())/2+.1)]
        gy,gx=np.gradient(a); x+=[np.log((gx[c]**2).mean()+.1)-np.log((gy[c]**2).mean()+.1),np.log((gx[rim]**2+gy[rim]**2).mean()+.1)-np.log((gx[c]**2+gy[c]**2).mean()+.1)]
    for i in range(3,11): a,b=F[i]-G(F[i],3),F[i+1]-G(F[i+1],3); x+=[(a*b)[c].mean()/np.sqrt((a*a)[c].mean()*(b*b)[c].mean()+1e-6)]
    fz=np.where(ok,f,g); h=fz-G(fz,4.); x+=[fz[c].mean()-fz[ring].mean(),h[c].std(),h[ring].std(),h[rim].std()]; return np.array(x,float)
AR=('real','ours','paste','prep','none'); X={k:[] for k in AR}; rl=[]
for t in tag.split('+'):
  for q in (('0139','0841','0009B') if t=='k1' else ('0139','0009B')):
    M=np.load(f'LABS/PUBLISH_DEC/work_painted-ink/v3/run/{t}-{q}.npz')['mask']; n=len(M); A=np.load(f'LABS/sameink/run/pub-{t}-{q}_win.npy',mmap_mode='r')
    for j in range(n):
        for i,k in enumerate(AR): X[k].append(feats(A[i*n+j],M[j]))
        rl.append(q)
X={k:np.nan_to_num(np.array(v)) for k,v in X.items()}; n=len(rl); fold=np.random.default_rng(4).permutation(n)%5
from scipy.stats import rankdata
def auc(y,s): r=rankdata(s); p=y==1; return (r[p].sum()-p.sum()*(p.sum()+1)/2)/p.sum()/(~p).sum()
def ridge(a,y,b,l=30.): mu,sd=a.mean(0),a.std(0)+1e-6; a,b=np.clip((a-mu)/sd,-4,4),np.clip((b-mu)/sd,-4,4); w=np.linalg.solve(a.T@a+l*np.eye(a.shape[1]),a.T@(y-.5)); return b@w
def forest(a,y,b,t=300):
    r=np.random.default_rng(0); s=np.zeros(len(b))
    for _ in range(t):
        k=r.integers(0,len(a),len(a)); F=r.choice(a.shape[1],3,False); th=[np.median(a[k][:,f]) for f in F]; h=lambda z:sum((z[:,f]>v).astype(int)<<i for i,(f,v) in enumerate(zip(F,th))); ha=h(a[k]); m=np.array([y[k][ha==i].mean() if (ha==i).any() else .5 for i in range(8)]); s+=m[h(b)]
    return s/t
def near(a,y,b,k=9): mu,sd=a.mean(0),a.std(0)+1e-6; a,b=(a-mu)/sd,(b-mu)/sd; d=((b[:,None]-a[None])**2).sum(2); i=np.argsort(d,1)[:,:k]; return y[i].mean(1)
for u,v,t in (('ours','real','our ink against real ink at home'),('paste','prep','laid bare papyrus against the same place'),('real','none','real ink against bare papyrus'),('ours','prep','our ink against bare papyrus')):
    Z=np.concatenate([X[u],X[v]]); y=np.r_[np.ones(n),np.zeros(n)]; g=np.r_[fold,fold]; o={}
    for nm,f in (('straight rule',ridge),('forest',forest),('neighbours',near)): s=np.zeros(2*n); [s.__setitem__(g==k,f(Z[g!=k],y[g!=k],Z[g==k])) for k in range(5)]; o[nm]=round(float(np.mean([auc(y[g==k],s[g==k]) for k in range(5)])),2)
    print(f'{t:48s}',o)
if len(sys.argv)>2:
    d=(X['ours']-X['real']).mean(0)/(X['real'].std(0)+1e-6); i=np.argsort(-abs(d))[:12]; print('largest gaps in spreads (feature, gap)',[(int(a),round(float(d[a]),2)) for a in i])

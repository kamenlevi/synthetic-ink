"""tell3.py : what gives our strokes away? feats(), judges() for any two piles of windows; as a program: on row s3 of the T9 (0139 + 0009B), single measures first"""
import sys; sys.path.append('LABS/sameink'); import same as S,numpy as np,cv2; from scipy.stats import rankdata; Q,G=S.Q,S.G; NAMES=[]
def feats(W,m):
    global NAMES; nm=[]; V=np.concatenate([W,W[-1:]]); f=Q.face(V); F,g,ok=Q.planes(V,f); ok&=(W>0).all(0); inn=cv2.distanceTransform(m.astype(np.uint8),cv2.DIST_L2,5); out=cv2.distanceTransform((~m).astype(np.uint8),cv2.DIST_L2,5); c=(inn>2)&ok; rim=((inn<=3)&m|(out<=3)&~m)&ok; ring=(out>6)&(out<=20)&ok; x=[]
    F=np.where(np.isfinite(F),F,np.nanmean(F)).astype(np.float32); lv=np.array([a[ring].mean() for a in F]); D=list(Q.D)
    for i,a in enumerate(F): b=a-lv[i]; x+=[b[c].mean(),b[c].std(),*(np.percentile(b[c],[5,95])-b[c].mean())]; nm+=[f'level {D[i]}',f'spread {D[i]}',f'low5 {D[i]}',f'high5 {D[i]}']
    for i in range(3,11):
        a=F[i]; L=[a]+[G(a,s) for s in (.7,1.4,2.8,5.6)]
        for n,(p,q) in enumerate(zip(L[:-1],L[1:])): d=(p-q)**2; x+=[np.log(d[c].mean()+.1)-np.log(d[ring].mean()+.1),np.log(d[rim].mean()+.1)-np.log((d[c].mean()+d[ring].mean())/2+.1)]; nm+=[f'grain in band{n} {D[i]}',f'grain rim band{n} {D[i]}']
        gy,gx=np.gradient(a); x+=[np.log((gx[c]**2).mean()+.1)-np.log((gy[c]**2).mean()+.1),np.log((gx[rim]**2+gy[rim]**2).mean()+.1)-np.log((gx[c]**2+gy[c]**2).mean()+.1)]; nm+=[f'fibre run {D[i]}',f'edge rim {D[i]}']
    for i in range(3,11): a,b=F[i]-G(F[i],3),F[i+1]-G(F[i+1],3); x+=[(a*b)[c].mean()/np.sqrt((a*a)[c].mean()*(b*b)[c].mean()+1e-6)]; nm+=[f'layers alike {D[i]}']
    fz=np.where(ok,f,g); h=fz-G(fz,4.); x+=[fz[c].mean()-fz[ring].mean(),h[c].std(),h[ring].std(),h[rim].std()]; nm+=['face lift','face rough in','face rough ring','face rough rim']; NAMES[:]=nm; return np.nan_to_num(np.array(x,float))
def auc(y,s): r=rankdata(s); p=y==1; return (r[p].sum()-p.sum()*(p.sum()+1)/2)/p.sum()/(~p).sum()
def ridge(a,y,b,l=30.): mu,sd=a.mean(0),a.std(0)+1e-6; a,b=np.clip((a-mu)/sd,-4,4),np.clip((b-mu)/sd,-4,4); w=np.linalg.solve(a.T@a+l*np.eye(a.shape[1]),a.T@(y-.5)); return b@w
def forest(a,y,b,t=300):
    r=np.random.default_rng(0); s=np.zeros(len(b))
    for _ in range(t):
        k=r.integers(0,len(a),len(a)); F=r.choice(a.shape[1],3,False); th=[np.quantile(a[k][:,f],r.uniform(.15,.85)) for f in F]; h=lambda z:sum((z[:,f]>v).astype(int)<<i for i,(f,v) in enumerate(zip(F,th))); ha=h(a[k]); m=np.array([y[k][ha==i].mean() if (ha==i).any() else .5 for i in range(8)]); s+=m[h(b)]
    return s/t
def near(a,y,b,k=9): mu,sd=a.mean(0),a.std(0)+1e-6; a,b=(a-mu)/sd,(b-mu)/sd; d=((b[:,None]-a[None])**2).sum(2); i=np.argsort(d,1)[:,:k]; return y[i].mean(1)
def judges(A,B,ga,gb,k=5,seed=4):
    """A ours, B real; ga, gb = groups (pieces): a group never stands on both sides"""
    Z=np.concatenate([A,B]); Z=np.c_[Z,np.abs(Z-np.median(B,0))]; y=np.r_[np.ones(len(A)),np.zeros(len(B))]; g=np.r_[ga,gb]; u=np.unique(g); fo=dict(zip(u,np.random.default_rng(seed).permutation(len(u))%k)); fold=np.array([fo[q] for q in g]); o={}
    for nm,f in (('straight',ridge),('forest',forest),('near',near)): s=np.full(len(y),np.nan); [s.__setitem__(fold==j,f(Z[fold!=j],y[fold!=j],Z[fold==j])) for j in range(k)]; o[nm]=round(float(np.mean([auc(y[fold==j],s[fold==j]) for j in range(k) if 0<y[fold==j].mean()<1])),2)
    return o
def single(A,B,top=22):
    y=np.r_[np.ones(len(A)),np.zeros(len(B))]; md=np.median(B,0); r=[(max(auc(y,q),1-auc(y,q)),'shift',i) for i,q in enumerate(np.concatenate([A,B]).T)]+[(auc(y,np.abs(q-md[i])),'wider',i) for i,q in enumerate(np.concatenate([A,B]).T)]; r=sorted(r,reverse=True)[:top]; return [(NAMES[i],w,round(float(a),2),round(float(A[:,i].mean()),2),round(float(B[:,i].mean()),2)) for a,w,i in r]
if __name__=='__main__':
    P='DISK/Prizes/SAMEINK/'; A=[];B=[];C=[];g=[]
    for q in ('0139','0009B'):
        M=np.load(P+f's3-{q}.npz')['mask']; W=np.load(P+f's3-{q}_win.npy',mmap_mode='r'); n=len(M)
        for j in range(n): B.append(feats(W[j],M[j])); A.append(feats(W[n+j],M[j])); g.append(f'{q}{j}')
    A,B=np.array(A),np.array(B); print(len(A),'places; ours against real',judges(A,B,g,g)); [print(*r) for r in single(A,B)]

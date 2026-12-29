"""patchy.py KIND : the judge. Is real ink's skin PATCHY (calm plates, busy cracks), and has the paint that? Local strength of the fine pattern and thin dark / bright lines at the face, ink against the bare papyrus of the same crop, in units of that bare papyrus. No net. The windows without ink, same outlines, are the empty check"""
import sys, glob, numpy as np, cv2
sys.path[:0]=['LABS/sameink']; import same as S
f4=np.float32; A='DISK/Prizes/SAMEINK/BANK_CLEAN/'; D='DISK/Prizes/PAINTER11/'; Z0=9.8
G=lambda a,s:cv2.GaussianBlur(a.astype(f4),(0,0),s,borderType=cv2.BORDER_REFLECT); bx=lambda a,n:cv2.boxFilter(a.astype(f4),-1,(n,n),borderType=cv2.BORDER_REFLECT); er=lambda q:cv2.erode(q.astype(np.uint8),np.ones((5,5),np.uint8))>0; fa=lambda q:cv2.distanceTransform((~q).astype(np.uint8),cv2.DIST_L2,5)>=20
ZS={'under 5-7':(5,8),'face 8-10':(8,11),'outside 11-13':(11,14)}
def one(X,ff,ok,a,b):
    X=np.where(ok[None],X.astype(f4),X[:,ok].mean(1)[:,None,None]).astype(f4); F=S.slid(X,(Z0-ff).astype(f4)); o=[]
    for lo,hi in ZS.values():
        for s,t,n in ((1.,2.,7),(2.,4.,11)):
            q=np.stack([G(v,s)-G(v,t) for v in F[lo:hi]]); e=np.log(np.mean([bx(v*v,n) for v in q],0)+.05); eb=e[b]; mu,sd=eb.mean(),eb.std()+1e-6; ei=(e[a]-mu)/sd; lo10,hi90=np.quantile(eb,[.1,.9]); u=(e-np.where(a,e[a].mean(),np.where(b,mu,0)))
            def lag(m,k): p=m[:,k:]&m[:,:-k]; r=m[k:]&m[:-k]; x=np.r_[u[:,k:][p],u[k:][r]]; y=np.r_[u[:,:-k][p],u[:-k][r]]; return (x*y).mean()/(np.sqrt((x*x).mean()*(y*y).mean())+1e-9) if len(x)>300 else np.nan
            kur=lambda m:np.mean([((v[m]-v[m].mean())**4).mean()/((v[m]-v[m].mean())**2).mean()**2 for v in q]); o+=[ei.mean(),np.log(ei.std()),(e[a]<lo10).mean()-.1,(e[a]>hi90).mean()-.1,lag(a,12)-lag(b,12),np.log(kur(a)/kur(b))]
        M=G(F[lo:hi].mean(0),1.2); xx,yy,xy=cv2.Sobel(M,cv2.CV_32F,2,0,ksize=3),cv2.Sobel(M,cv2.CV_32F,0,2,ksize=3),cv2.Sobel(M,cv2.CV_32F,1,1,ksize=3); t=(xx+yy)/2; d=np.sqrt(((xx-yy)/2)**2+xy**2); dark,bright=np.maximum(t+d,0),np.maximum(d-t,0)
        for l in (dark,bright): q9=np.quantile(l[b],.95); o+=[np.log(l[a].mean()/l[b].mean()),(l[a]>q9).mean()/.05-1]
    return o
nm=[f'{z} | {k}' for z in ZS for k in [f'{b} {t}' for b in ('1-2 px','2-4 px') for t in ('strength','scatter of strength','very calm px, more','very busy px, more','patches hang together at 12 px, more','heavy tails, more')]+['dark lines, mean','dark lines, strongest','bright lines, mean','bright lines, strongest']]
r=np.random.default_rng(6); T={k:[] for k in ('real','spread','one','none')}; c=np.zeros((160,160),bool); c[16:144,16:144]=1
z=np.load(A+'D.npz'); ro=z['roll'].astype(str); row=np.concatenate([np.load(f)['row'] for f in sorted(glob.glob(D+'stats_[0-9].npz'))]); row=np.sort(r.permutation(row[ro[row]=='0139'])[:320]); V=np.load(A+'V.npy',mmap_mode='r'); R=np.load(A+'R.npy',mmap_mode='r'); f=z['f']
for i in row:
    X=np.asarray(V[i]); q=np.asarray(R[i]); ok=(X>0).all(0)&(f[i]>1); a,b=er(q==1)&ok&c,(q==2)&fa(q==1)&ok&c
    if a.sum()>600 and b.sum()>600: T['real'].append(one(X,np.where(ok,f[i],np.median(f[i][ok])),ok,a,b))
for p in sorted(glob.glob(D+'LOOK_[0-9].npz')):
    w=np.load(p); m,ok,ff=(w[k] for k in ('m','ok','ff'))
    for k in ('spread','one','none'):
        X=w[k]
        for i in range(len(m)):
            a,b=er(m[i])&ok[i]&c,fa(m[i])&ok[i]&c
            if a.sum()>600 and b.sum()>600: T[k].append(one(X[i],ff[i],ok[i],a,b))
T={k:np.array(v) for k,v in T.items()}; print({k:len(v) for k,v in T.items()}); M={k:np.nanmean(v,0) for k,v in T.items()}; E={k:np.nanstd(v,0)/np.sqrt(len(v)) for k,v in T.items()}
print(f'{"":62s} real (in errors)   spread   dial 1   none')
for i,n in enumerate(nm):
    s=(M['real'][i]-M['none'][i])/np.hypot(E['real'][i],E['none'][i])
    print(f'{n:62s} {M["real"][i]:+.3f} ({s:+5.1f})  {M["spread"][i]:+.3f}  {M["one"][i]:+.3f}  {M["none"][i]:+.3f}{"   <<" if abs(s)>4 else ""}')

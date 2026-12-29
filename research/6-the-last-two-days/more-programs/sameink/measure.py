"""
Each stroke = one connected piece of ink. INK px: 2 px or more inside it. BESIDE px: 12 to 40 px away, nearest to this stroke, not ink. Everything counted from the sheet's written face, found on the stack as it is
(half way between the sheet's own peak and the dip beside it). d < 0 = into the sheet, d > 0 = towards the reader. 1 px = 9.4 um (0841, 0009B: 8.6)."""
import os,sys,time,json; os.environ['OMP_NUM_THREADS']='1'
import numpy as np,cv2; cv2.setNumThreads(1); f4=np.float32
H='TMP'; B='LABS/copy/BIG'; D=np.arange(-7,6); EB=np.arange(-12,25)
bl=lambda a,s:cv2.GaussianBlur(a,(0,0),s,borderType=cv2.BORDER_REFLECT)
def face(V,thr=78.,mid=7.5,reach=5,drop=6.):
    """painted_ink.face.halfway_face, the same rule, faster"""
    G=np.stack([bl(v.astype(f4),2.) for v in V]); L=len(V); w=np.exp(-.5*(np.arange(-2,3)/.5)**2).astype(f4); w/=w.sum()
    P=np.concatenate([G[1:2],G[0:1],G,G[-1:],G[-2:-1]]); S=sum(w[k]*P[k:k+L] for k in range(5)); z=np.arange(L)[:,None,None]; E=np.full((1,)+S.shape[1:],-1e9,f4)
    pk=(S>=np.concatenate([E,S[:-1]]))&(S>np.concatenate([S[1:],E]))&(S>thr-12); d=np.where(pk,np.abs(z-(mid-1.5)).astype(f4)-.02*(S-thr),1e9); p=d.argmin(0); ok=d.min(0)<reach+1
    peak=np.take_along_axis(S,p[None],0)[0]; out=z>=p[None]; low=np.minimum.accumulate(np.where(out,S,1e9),0); rise=out&(S>low+3.); r=np.where(rise.any(0),rise.argmax(0),L); dip=np.where(out&(z<=r[None]),S,1e9).min(0); ok&=peak-dip>=drop
    h=(peak+dip)/2; un=(z>p[None])&(S<h[None]); c=np.where(un.any(0),un.argmax(0),L); ok&=c<L; c=np.clip(c,1,L-1); a=np.take_along_axis(S,(c-1)[None],0)[0]; b=np.take_along_axis(S,c[None],0)[0]
    f=c-1+(a-h)/np.maximum(a-b,1e-3); return np.where(ok&(V.min(0)>0),f,np.nan).astype(f4)
def planes(V,f):
    """layers parallel to the face -> [13,y,x], nan where there is no layer"""
    ok=np.isfinite(f); g=bl(np.where(ok,f,0).astype(f4),3)/(bl(ok.astype(f4),3)+1e-3); F=[]; W=V.astype(f4)
    for d in D:
        z=g+d; k=np.clip(np.floor(z).astype(int),0,len(V)-2); t=z-k; a=np.take_along_axis(W,k[None],0)[0]*(1-t)+np.take_along_axis(W,(k+1)[None],0)[0]*t; a[(z<0)|(z>len(V)-1)|~ok]=np.nan; F.append(a)
    return np.stack(F),g,ok
def strokes(V,ink,noring,use):
    """ink bool: the px called ink; noring: px that may not serve as papyrus beside; use: px that may be measured at all -> rows, edge sums"""
    f=face(V); F,g,ok=planes(V,f); use=use&ok; dist,lab=cv2.distanceTransformWithLabels((~ink).astype(np.uint8),cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_CCOMP); inn=cv2.distanceTransform(ink.astype(np.uint8),cv2.DIST_L2,5); n=lab.max()+1
    core=ink&(inn>2)&use; ring=~ink&~noring&(dist>12)&(dist<=40)&use; lc,lr=lab[core],lab[ring]; nc=np.bincount(lc,minlength=n); nr=np.bincount(lr,minlength=n); go=np.flatnonzero((nc>=200)&(nr>=400))
    if not len(go): return None,None,None
    def mean(a,m,l):
        v=a[m]; o=np.isfinite(v); k=np.bincount(l[o],minlength=n); s=np.bincount(l[o],np.where(o,v,0)[o],minlength=n); return np.where(k>50,s/np.maximum(k,1),np.nan)[go]
    ci=[mean(a,core,lc) for a in F]; ri=[mean(a,ring,lr) for a in F]; i1,i2=int(np.flatnonzero(D==-2)[0]),int(np.flatnonzero(D==-1)[0]); P=(F[i1]+F[i2])/2; o=np.isfinite(P); fill=lambda a:np.where(np.isfinite(a),a,(bl(np.where(np.isfinite(a),a,0).astype(f4),6)/(bl(np.isfinite(a).astype(f4),6)+1e-3))).astype(f4)
    P=fill(P); G=[P]+[bl(P,s) for s in (1.,2.,4.,8.)]; R=[]
    for a,b in zip(G[:-1],G[1:]): q=(a-b)**2; R+=[np.sqrt(mean(q,core,lc)),np.sqrt(mean(q,ring,lr))]
    x,y=fill(F[i2]),fill(F[i1-1]); x=x-bl(x,4.); y=y-bl(y,4.); lk=[mean(x*y,m,l)/np.sqrt(mean(x*x,m,l)*mean(y*y,m,l)) for m,l in ((core,lc),(ring,lr))]
    fz=np.where(ok,f,g); hi=(fz-bl(fz.astype(f4),4.))**2; lift=mean(fz,core,lc)-mean(fz,ring,lr); ro=[np.sqrt(mean(hi,core,lc)),np.sqrt(mean(hi,ring,lr))]; wd=4*np.where(np.bincount(lab[ink],minlength=n)>0,np.bincount(lab[ink],inn[ink],minlength=n)/np.maximum(np.bincount(lab[ink],minlength=n),1),0)[go]
    rows=np.stack([go,nc[go],nr[go],wd]+ci+ri+R+lk+[lift]+ro,1).astype(f4)
    base=np.full(n,np.nan); base[go]=(ri[i1]+ri[i2])/2; sd=np.where(ink,-inn,dist); m=use&~noring&(sd>EB[0]-.5)&(sd<EB[-1]+.5)&np.isfinite(base[lab]); e=np.rint(sd[m]-EB[0]).astype(int); v=P[m]-base[lab[m]]
    return rows,np.bincount(e,v,minlength=len(EB)),np.bincount(e,minlength=len(EB))
def real(i,n):
    T=np.load(B+'/TEACH.npz'); J=[(p,w) for p in range(5) for w in range(len(T[T.files[p]])) if T[T.files[p]][w].any()]; o=[];E=[];M=[];C=[]; t0=time.time(); V=[np.load(f'DISK/Prizes/atra9/{k}/v.npy',mmap_mode='r') for k in T.files]; L=[np.load(f'DISK/Prizes/OURREADER_W/labels/{k}_b.npy',mmap_mode='r') for k in T.files]; tm=[T[k] for k in T.files]
    for a,(p,w) in enumerate(J[i::n]):
        b=np.asarray(L[p][w]); use=np.kron(tm[p][w],np.ones((16,16),bool)); ink=b==1; q=ink&use
        if q.sum()<200: continue
        y,x=np.flatnonzero(q.any(1)),np.flatnonzero(q.any(0)); s=np.s_[max(0,y[0]-48):y[-1]+49,max(0,x[0]-48):x[-1]+49]; r,e,c=strokes(np.asarray(V[p][w][(slice(None),)+s]),ink[s],np.zeros_like(ink[s]),use[s])
        if r is None: continue
        o.append(np.concatenate([np.full((len(r),1),p),np.full((len(r),1),w),r],1)); E.append(e);C.append(c);M.append((p,w))
        if a%20==0: print(i,a,len(J[i::n]),round(time.time()-t0),'s',sum(map(len,o)),'strokes',flush=True)
    np.savez(f'{H}/parts/real_{i}_{n}.npz',rows=np.concatenate(o).astype(f4),edge=np.array(E),edgen=np.array(C),win=np.array(M)); print('done real',i,len(M),'windows',sum(map(len,o)),'strokes',round(time.time()-t0),'s',flush=True)
def made(i,n):
    v=np.load(B+'/L1/v.npy',mmap_mode='r'); b=np.load(B+'/L1/b.npy',mmap_mode='r'); z=np.load(B+'/L1/PLACES.npz'); keep=np.flatnonzero(z['kept']==0); assert len(keep)==len(v); t0=time.time(); o=[];E=[];C=[];M=[]
    for j in range(i,len(v),n):
        V=np.asarray(v[j]); L=np.asarray(b[j]); A=[cv2.dilate((L==k).astype(np.uint8),np.ones((5,5),np.uint8))>0 for k in (1,0)]; far=[cv2.dilate(a.astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(21,21)))>0 for a in A]
        for who in (0,1):
            r,e,c=strokes(V,A[who],far[1-who],np.ones_like(A[0]))
            if r is None: continue
            o.append(np.concatenate([np.full((len(r),1),who),np.full((len(r),1),keep[j]),r],1)); E.append(e);C.append(c);M.append((who,keep[j]))
        if (j-i)//n%300==0: print(i,j,len(v),round(time.time()-t0),'s',flush=True)
    np.savez(f'{H}/parts/made_{i}_{n}.npz',rows=np.concatenate(o).astype(f4),edge=np.array(E),edgen=np.array(C),win=np.array(M)); print('done made',i,len(M),round(time.time()-t0),'s',flush=True)
def base(i,n):
    """the control for real ink: every real stroke's own outline laid on papyrus of the SAME window that the ink map calls bare (13 px or more from all ink, 95 of 100 px bare), measured by the same rule"""
    T=np.load(B+'/TEACH.npz'); J=[(p,w) for p in range(5) for w in range(len(T[T.files[p]])) if T[T.files[p]][w].any()]; o=[];E=[];M=[];C=[]; t0=time.time(); V=[np.load(f'DISK/Prizes/atra9/{k}/v.npy',mmap_mode='r') for k in T.files]; L=[np.load(f'DISK/Prizes/OURREADER_W/labels/{k}_b.npy',mmap_mode='r') for k in T.files]; tm=[T[k] for k in T.files]; got=[0,0]
    for a,(p,w) in enumerate(J[i::n]):
        b=np.asarray(L[p][w]); use=np.kron(tm[p][w],np.ones((16,16),bool)); ink=b==1; q=(ink&use).astype(np.uint8)
        if q.sum()<200: continue
        k,lab,st,_=cv2.connectedComponentsWithStats(q,connectivity=8); d=cv2.distanceTransform((~ink).astype(np.uint8),cv2.DIST_L2,5); bare=(b==0)&use; r=np.random.default_rng([7,p,w]); X=np.zeros_like(ink); taken=np.zeros_like(ink)
        for c in sorted(range(1,k),key=lambda c:-st[c,4]):
            x0,y0,W,H_,ar=st[c]
            if ar<300: continue
            m=lab[y0:y0+H_,x0:x0+W]==c; yy,xx=np.nonzero(m); pick=slice(None,None,max(1,len(yy)//1500)); got[1]+=1
            for _ in range(150):
                y,x=int(r.integers(0,1025-H_)),int(r.integers(0,1025-W)); Y,Z=yy[pick]+y,xx[pick]+x
                if bare[Y,Z].mean()>=.95 and d[Y,Z].min()>=13 and not taken[Y,Z].any(): X[yy+y,xx+x]=1; t=np.zeros_like(X,np.uint8); t[yy+y,xx+x]=1; taken|=cv2.dilate(t,np.ones((9,9),np.uint8))>0; got[0]+=1; break
        if not X.any(): continue
        y,x=np.flatnonzero(X.any(1)),np.flatnonzero(X.any(0)); s=np.s_[max(0,y[0]-48):y[-1]+49,max(0,x[0]-48):x[-1]+49]; R,e,c=strokes(np.asarray(V[p][w][(slice(None),)+s]),X[s],(d<=12)[s],use[s])
        if R is None: continue
        o.append(np.concatenate([np.full((len(R),1),p),np.full((len(R),1),w),R],1)); E.append(e);C.append(c);M.append((p,w))
        if a%40==0: print(i,a,len(J[i::n]),round(time.time()-t0),'s',sum(map(len,o)),'laid',got,flush=True)
    np.savez(f'{H}/parts/base_{i}_{n}.npz',rows=np.concatenate(o).astype(f4),edge=np.array(E),edgen=np.array(C),win=np.array(M)); print('done base',i,len(M),'windows',sum(map(len,o)),'laid',got,round(time.time()-t0),'s',flush=True)
def check():
    """known answers: the fast face against the package's own; and the ring's estimate against the exact difference, on pieces painted here"""
    sys.path[:0]=['LABS/PUBLISH_DEC/painted-ink']; from painted_ink import face as PF,ink,files; import glob
    for f in sorted(glob.glob('LABS/PUBLISH_DEC/painted-ink/examples/pieces/*.tif')):
        V=files.read_stack(f); a,b=face(V),PF.halfway_face(V); k=np.isfinite(a)&np.isfinite(b); O=files.read('LABS/PUBLISH_DEC/painted-ink/examples/outline.tif')>0; W,key,_,_=ink.paint(V,O,files.recipe('film'),7); r,_,_=strokes(W,O,np.zeros_like(O),np.ones_like(O)); r0,_,_=strokes(V,O,np.zeros_like(O),np.ones_like(O))
        g=face(W); F,_,_=planes(W,g); F0,_,_=planes(V,g); core=O&(cv2.distanceTransform(O.astype(np.uint8),cv2.DIST_L2,5)>2); ex=[np.nanmean((F-F0)[k_][core]) for k_ in range(len(D))]; wt=r[:,1]/r[:,1].sum(); est=((r[:,4:17]-r[:,17:30])*wt[:,None]).sum(0); e0=((r0[:,4:17]-r0[:,17:30])*wt[:,None]).sum(0)
        print(os.path.basename(f),'face same on',round(float((np.isfinite(a)==np.isfinite(b)).mean()),4),'largest gap',round(float(np.abs(a-b)[k].max()),4)); print('  exact  ',np.round(ex,1).tolist()); print('  by ring',np.round(est,1).tolist()); print('  ring, before painting',np.round(e0,1).tolist())
if __name__=='__main__':
    a=sys.argv; check() if a[1]=='check' else globals()[a[1]](int(a[2]),int(a[3]))

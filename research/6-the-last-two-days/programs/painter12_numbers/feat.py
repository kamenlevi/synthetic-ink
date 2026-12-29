"""feat.py : the judge, 29 Dec 2026. What does real ink have that the painted ink hasn't? Numbers round each px of the flattened stack (face at layer 9.8), no net, no reader.
real = teaching crops of PHerc 0139 that painter 12 itself measured (no stranger, no banned name); paint = the look's 150 strokes (spread, dial 1, none). -> scratchpad feat_*.npz"""
import sys, glob, os, numpy as np, cv2
sys.path[:0]=['LABS/sameink']; import same as S
f4=np.float32; OUT='TMP'; os.makedirs(OUT,exist_ok=True); A='DISK/Prizes/SAMEINK/BANK_CLEAN/'; D='DISK/Prizes/PAINTER11/'; Z0=9.8
G=lambda a,s:cv2.GaussianBlur(a.astype(f4),(0,0),s,borderType=cv2.BORDER_REFLECT); bx=lambda a,n:cv2.boxFilter(a.astype(f4),-1,(n,n),borderType=cv2.BORDER_REFLECT); er=lambda q:cv2.erode(q.astype(np.uint8),np.ones((5,5),np.uint8))>0; fa=lambda q:cv2.distanceTransform((~q).astype(np.uint8),cv2.DIST_L2,5)>=20
SC=(1.,2.,4.,8.,16.); names=[f'grey{s} z{z}' for s in (1.2,4,10) for z in range(17)]+[f'band{a}-{b} z{z}' for a,b in zip(SC[:-1],SC[1:]) for z in range(17)]+[f'like z{z}' for z in range(16)]+[f'skew{n} d{d}' for n in (9,21) for d in range(4)]+[f'relief{a}-{b}' for a,b in zip(SC[:-1],SC[1:])]+[f'bump{s}' for s in (2,4,8,16)]+['slope2','slope6','step z8','step z9','step z10','step z11']
def feats(X,ff,ok):
    """X [17, y, x] raw greys, ff the face, ok where full -> [n features, y, x], each less the window's own mean"""
    X=np.where(ok[None],X.astype(f4),X[:,ok].mean(1)[:,None,None]).astype(f4); F=S.slid(X,(Z0-ff).astype(f4)); o=[]
    for s in (1.2,4,10): o+=[G(a,s) for a in F]
    L={s:np.stack([G(a,s) for a in F]) for s in SC}
    for a,b in zip(SC[:-1],SC[1:]): q=L[a]-L[b]; n=int(2*round(b)+1); o+=[np.log(bx(v*v,max(5,n))+.05) for v in q]
    q=L[1.]-L[4.]; e=[bx(v*v,11) for v in q]; o+=[bx(q[z]*q[z+1],11)/np.sqrt(e[z]*e[z+1]+1e-3) for z in range(16)]
    for n in (9,21):
        for lo,hi in ((0,4),(4,8),(8,11),(11,17)): v=F[lo:hi]-L[8.][lo:hi]; m2=np.mean([bx(a*a,n) for a in v],0); m3=np.mean([bx(a*a*a,n) for a in v],0); o.append(m3/(m2**1.5+1e-2))
    f=ff.astype(f4); g={s:G(f,s) for s in SC}; o+=[np.log(bx((g[a]-g[b])**2,int(2*round(b)+1))+1e-4) for a,b in zip(SC[:-1],SC[1:])]; o+=[g[1.]-G(f,s) for s in (2,4,8,16)]
    for s in (2,6): h=G(f,s); o.append(np.log(cv2.Sobel(h,cv2.CV_32F,1,0)**2+cv2.Sobel(h,cv2.CV_32F,0,1)**2+1e-5))
    o+=[bx(F[z+1]-F[z-1],5) for z in (8,9,10,11)]
    o=np.stack(o); return o-o[:,ok].mean(1)[:,None,None]
def take(o,a,b,r,n=60):
    a,b=np.flatnonzero(a.ravel()),np.flatnonzero(b.ravel())
    if len(a)<150 or len(b)<150: return None
    v=o.reshape(len(o),-1); return v[:,r.choice(a,n,replace=False)].T,v[:,r.choice(b,n,replace=False)].T
if __name__=='__main__':
    r=np.random.default_rng(5); what=sys.argv[1]; I,B,W=[],[],[]
    if what=='real':
        z=np.load(A+'D.npz'); wn,ro=z['win'].astype(str),z['roll'].astype(str); row=np.concatenate([np.load(f)['row'] for f in sorted(glob.glob(D+'stats_[0-9].npz'))]); row=row[ro[row]=='0139']; row=np.sort(r.permutation(row)[:300]); V=np.load(A+'V.npy',mmap_mode='r'); R=np.load(A+'R.npy',mmap_mode='r'); f=z['f']; c=np.s_[:,16:144,16:144]
        for i in row:
            X=np.asarray(V[i]); q=np.asarray(R[i]); full=(X>0).all(0)&(f[i]>1); ff=np.where(full,f[i],np.median(f[i][full])); o=feats(X,ff,full); m=np.zeros((160,160),bool); m[16:144,16:144]=1; t=take(o,er(q==1)&full&m,(q==2)&fa(q==1)&full&m,r)
            if t: I.append(t[0]); B.append(t[1]); W.append(wn[i])
        np.savez(OUT+'feat_real.npz',I=np.array(I,f4),B=np.array(B,f4),win=np.array(W),names=np.array(names)); print(len(I),'real crops',I[0].shape)
    else:
        for p in sorted(glob.glob(D+'LOOK_[0-9].npz')):
            z=np.load(p); m,ok,ff,w,g=(z[k] for k in ('m','ok','ff','winding','g')); X=z[what]
            for i in range(len(m)):
                q=np.zeros((160,160),bool); q[16:144,16:144]=1; t=take(feats(X[i],ff[i],ok[i]),er(m[i])&ok[i]&q,fa(m[i])&ok[i]&q,r)
                if t: I.append(t[0]); B.append(t[1]); W.append(f'{w[i]}|{g[i]:.3f}')
        np.savez(OUT+f'feat_{what}.npz',I=np.array(I,f4),B=np.array(B,f4),win=np.array(W),names=np.array(names)); print(what,len(I),'strokes')

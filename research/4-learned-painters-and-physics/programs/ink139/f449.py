"""lab ink139 f449.py <part> <parts>: the test page. Per letter, arm and body (letter / no-ink twin / plants): log mean grey and fine power in 17 layers at the outline and its bare spots, and the two sheet heights. Writes out/F449_<part>.npz.
Copied, with md5: site choice = tratio2/tr2.py 560c8351 letters() (the free test done at once with cv2.filter2D); E4 = train3arms11.py d4d7d2b9 height() + depth.py 3a8b3d00 h_site(); surface() = efree/efree.py; label pieces = cg5.py Pack.
Opens only the windows of OPEN_449.tsv."""
import sys, os, json, csv, hashlib, time, numpy as np, cv2; from scipy import ndimage as ndi
cv2.setNumThreads(1); LB='LABS/'; PK='LABS/first_painters/data/cgen5/pack'; EX='LABS/checks/work/ext2/faint449/OPEN_449.tsv'; OUT=f'{LB}/ink139/out'
md5=lambda f: hashlib.md5(open(f,'rb').read()).hexdigest(); el=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(17,17)); SIG=2.; ZZ=np.arange(17)
g_=np.mgrid[-160:161:2,-160:161:2].reshape(2,-1).T; OFF=g_[np.lexsort((g_[:,1],g_[:,0],(g_**2).sum(1)))][1:]
def rows(f): A=np.load(f,mmap_mode='r'); off,sh,dt=A.offset,A.shape[1:],A.dtype; del A; n=int(np.prod(sh)); return lambda i: np.fromfile(f,dt,n,offset=off+i*n*dt.itemsize).reshape(sh)
def surface(p): v=ndi.gaussian_filter1d(np.asarray(p,float),1.); g=np.diff(v); k=int(np.clip(np.argmax(np.abs(g)),1,len(g)-2)); a,b,c=g[k-1:k+2]; d=a-2*b+c; return k+.5+(.5*(a-c)/d if abs(d)>1e-9 else 0.)
def height(B): hs=np.stack([cv2.GaussianBlur(np.asarray(x,np.float32),(0,0),SIG) for x in B]); gr=np.diff(hs,axis=0); G=np.clip(gr if hs[:3].mean()<hs[-3:].mean() else -gr,0,None); G=G*(G>=np.partition(G,-3,axis=0)[-3]); z=(G*(ZZ[:-1,None,None]+.5)).sum(0)/G.sum(0).clip(1e-6); return cv2.GaussianBlur(z.astype(np.float32),(0,0),SIG)
def e4(V,ok,p,k):
    H,Wd=V.shape[1:]; cy,cx=p[0]+k.shape[0]//2,p[1]+k.shape[1]//2; ty,tx=int(np.clip(cy-80,0,H-160)),int(np.clip(cx-80,0,Wd-160)); Kt=np.zeros((H,Wd),bool); Kt[p[0]:p[0]+k.shape[0],p[1]:p[1]+k.shape[1]]=k; Kt=Kt[ty:ty+160,tx:tx+160]
    d=cv2.distanceTransform((~Kt).astype(np.uint8),cv2.DIST_L2,cv2.DIST_MASK_PRECISE); r=(d>=11)&(d<=20)&ok[ty:ty+160,tx:tx+160]; return float(height(V[:,ty:ty+160,tx:tx+160])[r].mean()) if r.sum()>=200 else np.nan
def moved(a,dy,dx,fill):
    """the map with its content moved UP dy and LEFT dx; what comes from outside is `fill`"""
    H,W=a.shape; o=np.full_like(a,fill); ys,xs=slice(max(0,-dy),min(H,H-dy)),slice(max(0,-dx),min(W,W-dx)); o[ys,xs]=a[max(0,dy):min(H,H+dy),max(0,dx):min(W,W+dx)]; return o
def sites(p,k,bad,vz):
    """TR2's bare spots for outline k at p: up to three 8-64 px away, one 64-160 px away"""
    H,W=bad.shape; h,w=k.shape; y0,x0=p; a0,b0=max(0,y0-160),max(0,x0-160); a1,b1=min(H-h,y0+160),min(W-w,x0+160); kf=k.astype(np.float32); sl=(slice(a0,a1+h),slice(b0,b1+w))
    f=lambda m: cv2.filter2D(m[sl].astype(np.float32),cv2.CV_32F,kf,anchor=(0,0),borderType=cv2.BORDER_CONSTANT)[:a1-a0+1,:b1-b0+1]
    free=(f(bad)<.5)&(f(vz)/k.sum()<.01); K=np.zeros((H,W),np.uint8); K[y0:y0+h,x0:x0+w]=k; bx=(slice(max(0,y0-165),min(H,y0+h+165)),slice(max(0,x0-165),min(W,x0+w+165))); dk=np.full((H,W),1e6,np.float32); dk[bx]=cv2.distanceTransform(1-K[bx],cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
    kd=cv2.dilate(np.pad(k,8).astype(np.uint8),el).astype(bool); near,D,used=[],None,[]
    def apart(p,q):
        da,db=q[0]-p[0],q[1]-p[1]
        if abs(da)>=h+8 or abs(db)>=w+8: return True
        o=np.zeros((h+16+2*abs(da),w+16+2*abs(db)),bool); o[abs(da):abs(da)+h+16,abs(db):abs(db)+w+16]=kd; z=np.zeros_like(o); z[abs(da)+8+da:abs(da)+8+da+h,abs(db)+8+db:abs(db)+8+db+w]=k; return not (o&z).any()
    for dy,dx in OFF:
        a,b=y0+int(dy),x0+int(dx)
        if a<a0 or b<b0 or a>a1 or b>b1 or not free[a-a0,b-b0]: continue
        d=dk[a:a+h,b:b+w][k].min(); far=64<d<=160
        if d<8 or (d<=64 and len(near)==3) or d>160 or (far and D is not None): continue
        if not all(apart(u,(a,b)) for u in used): continue
        if d<=64: near.append((a,b)); used.append((a,b))
        else: D=(a,b); used.append(D)
        if len(near)==3 and D is not None: break
    return near,D
def prof(V,F2,p,k):
    """log mean grey, half log fine power, per layer"""
    s=(slice(None),slice(p[0],p[0]+k.shape[0]),slice(p[1],p[1]+k.shape[1])); return np.log(np.maximum(V[s][:,k].astype(np.float64).mean(1),1e-6)),.5*np.log(np.maximum(F2[s][:,k].astype(np.float64).mean(1),1e-6)),V[s][:,k].astype(np.float32).mean(1)
def body(V,F2,ok,bad,vz,p,k):
    """-> dict or a reason: L, F (own, N1, N2, N3, D) x 17, hE4, hC, sites"""
    near,D=sites(p,k,bad,vz)
    if not near: return 'no bare spot 8-64 px away'
    S=[p]+(near+[None]*3)[:3]+[D]; L=np.full((5,17),np.nan); F=L.copy(); G=[None]*5
    for i,q in enumerate(S):
        if q is not None: L[i],F[i],G[i]=prof(V,F2,q,k)
    m=[G[i] for i in (2,3) if G[i] is not None]; f=[G[i] for i in (1,2,3) if G[i] is not None]
    return dict(L=L,F=F,e4=e4(V,ok,p,k),hc=surface(np.mean(m,0)) if m else np.nan,hf=surface(np.mean(f,0)),S=np.array([(-1,-1) if q is None else q for q in S]))
def main(part,parts):
    md5(EX)=='2352c13689671780af5193c4699eb36a' or sys.exit('window list md5'); OPEN=[r['window'] for r in csv.DictReader(open(EX),delimiter='\t')]; f=f'{LB}/tratio2/out/TR2_LETTERS_i.npz'; md5(f).startswith('0c3bb45b') or sys.exit('letters md5'); z=np.load(f,allow_pickle=True); z={q:z[q] for q in z.files}; sel=np.isfinite(np.load(f'{LB}/tratio2/out/TR2_i.npz')['l4']); MV=json.load(open(f'{OUT}/MOVES_449.json')); W={w['win']:w for w in json.load(open(f'{PK}/MANIFEST_V5.json'))['windows']}; st=json.load(open(f'{PK}/STORES.json'))['stores']; sh=z['kshape']; K=[np.unpackbits(np.asarray(p,np.uint8))[:int(np.prod(s))].reshape(s).astype(bool) for p,s in zip(z['K'],sh)]
    C=[]; why={}; same=[0,0]; t0=time.time()
    for n in OPEN[part::parts]:
        s,i=st[n][0],st[n][1]; V=rows(f'{PK}/sv_{s}.npy')(i); t0_=rows(f'{PK}/t_{s}.npy')(i); pap=np.unpackbits(rows(f'{PK}/pap_{s}.npy')(i),axis=-1).astype(bool)[:,:1024]; strip=np.zeros((1024,1024),bool)
        for m in W[n]['mask']: strip[slice(None,128) if 'N' in m else slice(-128,None) if 'S' in m else slice(None),slice(None,128) if 'W' in m else slice(-128,None) if 'E' in m else slice(None)]=True
        pap&=~strip; ink=t0_>=128; lab0,_=ndi.label(ndi.binary_closing(ink,iterations=3)&ink); vz=(V==0).mean(0).astype(np.float32); F2=np.stack([(lambda x: (x-cv2.GaussianBlur(x,(0,0),2.))**2)(x.astype(np.float32)) for x in V]); my,mx=MV[n]['move']
        for arm,(dy,dx) in (('LIE',(0,0)),('MOVED',(my,mx)),('WRONG',(-my,-mx))):
            t=moved(t0_,dy,dx,100); lab=moved(lab0,dy,dx,0); unk=moved(np.zeros((1024,1024),np.uint8),dy,dx,1).astype(bool); ok=(lab==0)&~unk; ok=ok&~strip if arm!='LIE' else ok; bad=cv2.dilate(((lab>0)|(t>=64)).astype(np.uint8),el).astype(bool)|~pap
            for q in np.flatnonzero(sel&(z['name'].astype(str)==n)):
                k=K[q]; o=tuple(int(v) for v in z['own'][q]); p=(o[0]-dy,o[1]-dx); w=lambda r: why.setdefault((arm,r),[]).append(int(q))
                n0=int(k.sum()); yy,xx=np.nonzero(k); yy,xx=yy+p[0],xx+p[1]; u=(yy>=0)&(xx>=0)&(yy<1024)&(xx<1024); u[u]=pap[yy[u],xx[u]]      # amendment 1: px outside the window or off the papyrus are cut off the outline
                if u.sum()<max(.8*n0,100): w('less than 80 % of the letter inside the window and on papyrus'); continue
                if not u.all(): yy,xx=yy[u],xx[u]; p=(int(yy.min()),int(xx.min())); k=np.zeros((yy.max()-p[0]+1,xx.max()-p[1]+1),bool); k[yy-p[0],xx-p[1]]=True; w('(kept, trimmed)')
                a=(slice(p[0],p[0]+k.shape[0]),slice(p[1],p[1]+k.shape[1]))
                if vz[a][k].mean()>=.01: w('empty px'); continue
                b=body(V,F2,ok,bad,vz,p,k)
                if isinstance(b,str): w(b); continue
                if arm=='LIE': same[1]+=1; same[0]+=int(np.array_equal(b['S'][1:4],z['near'][q]) and np.array_equal(b['S'][4],z['D'][q]))
                C.append((q,arm,'letter',b)); D=tuple(b['S'][4])
                if D[0]<0: continue
                u=body(V,F2,ok,bad,vz,D,k)
                if isinstance(u,str): w('twin: '+u); continue
                C.append((q,arm,'twin',u))
                if arm=='MOVED' and np.isfinite(u['hc']):
                    r=int(round(u['hc'])); X=np.zeros((1024,1024)); X[D[0]:D[0]+k.shape[0],D[1]:D[1]+k.shape[1]][k]=.08; zs=[x for x in (r,r+1,r+2) if 0<=x<17]
                    for nm,(ay,ax) in (('plant',(0,0)),('plant_off',(my,mx))):   # outline off by the move, down and right, as the public labels lie
                        ys,xs=np.nonzero(k); ys,xs=ys+D[0]+ay,xs+D[1]+ax
                        if ys.max()>1023 or xs.max()>1023: continue
                        c=dict(u); c['L']=u['L'].copy(); g=V[:,ys,xs].astype(np.float64); e=g.copy(); e[zs]*=1+X[ys,xs]; c['L'][0]=u['L'][0]+np.log(e.mean(1))-np.log(g.mean(1)); C.append((q,arm,nm,c))
    np.savez(f'{OUT}/F449_{part}.npz',q=np.array([c[0] for c in C]),arm=np.array([c[1] for c in C]),body=np.array([c[2] for c in C]),L=np.array([c[3]['L'] for c in C]),F=np.array([c[3]['F'] for c in C]),S=np.array([c[3]['S'] for c in C]),e4=np.array([c[3]['e4'] for c in C]),hc=np.array([c[3]['hc'] for c in C]),hf=np.array([c[3]['hf'] for c in C]),why=json.dumps({'|'.join(a):b for a,b in why.items()}),same=np.array(same)); print('part',part,'rows',len(C),"spots as TR2's own",same,'left out',{'|'.join(a):len(b) for a,b in why.items()},round(time.time()-t0),'s')
if __name__=='__main__': main(int(sys.argv[1]),int(sys.argv[2]))

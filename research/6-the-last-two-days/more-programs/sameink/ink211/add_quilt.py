p='LABS/sameink/ink211/lay8.py'; s=open(p).read()
new='''PS=int(os.environ.get('PS',16)); PR=int(os.environ.get('PR',0)) or PS//2+6; CAP=float(os.environ.get('CAP',.2)); Z0=9.8
sd=lambda m:np.where(m,-cv2.distanceTransform(m.astype(np.uint8),cv2.DIST_L2,5),cv2.distanceTransform((~m).astype(np.uint8),cv2.DIST_L2,5)).astype(f4)
_F={}
def flat(D,b):
    """piece b with its face laid flat at layer Z0 -> stack, valid px, distance from its label's edge"""
    if b not in _F: X,R,f,lv,E,q=D.get(b); full=(X>0).all(0)&(f>1); ff=HO.full(np.where(full,f,0),full,5.); A=S.slid(np.where(full[None],X,X.mean((1,2),keepdims=True)).astype(f4),(Z0-ff).astype(f4)); _F[b]=(A,full,sd(dil(R==1,2)))
    return _F[b]
def quilt(D,j,me,m,ff,lv,E,r,pool,tries=70):
    """the whole stroke out of small patches (one every PS px, PR px to each side) of MANY pieces, each as far from its own label's edge as the spot it goes to; of `tries` drawn by lot one of the best fitting is taken; sewn band by band. No piece gives more than CAP of it"""
    h,w=me.shape; t=sd(m); C=np.zeros((17,h,w),f4); got=np.zeros((h,w),bool); cst=np.full((h,w),Z0,f4); lib={}; use={}; z=np.arange(17,dtype=f4)[:,None,None]; wz=np.exp(-.5*((Z0-z-1.5)/3.)**2)
    pool=[int(b) for b in r.permutation(pool)][:26]
    for b in pool: A,ok,s=flat(D,b); lb,Eb=D.get(b)[3:5]; lib[b]=(L.refit(A,cst,lb,Eb,lv,E),ok,s)
    oy,ox=int(r.integers(PS)),int(r.integers(PS)); c=[(y,x) for y in range(oy-PS,h+PS,PS) for x in range(ox-PS,w+PS,PS)]; c=[(int(np.clip(y+r.integers(-3,4),0,h-1)),int(np.clip(x+r.integers(-3,4),0,w-1))) for y,x in c]; c=[q for q in c if me[max(0,q[0]-PS//2):q[0]+PS//2+1,max(0,q[1]-PS//2):q[1]+PS//2+1].any()]; tot=0; big=0
    for y,x in c:
        y0,y1,x0,x1=max(0,y-PR),min(h,y+PR+1),max(0,x-PR),min(w,x+PR+1); sl=np.s_[y0:y1,x0:x1]; best=[]; have=got[sl]
        for _ in range(tries):
            b=pool[int(r.integers(len(pool)))]
            if use.get(b,0)>CAP*max(1,len(c)): continue
            A,ok,s=lib[b]; v=int(r.integers(4)); k=int(r.integers(h*w)); by,bx=divmod(k,w); st=float(np.clip(t[y,x],-14,11)); 
            if abs(float(np.clip(s[by,bx],-14,11))-st)>4 or not (y-y0<=by<h-(y1-y-1) and x-x0<=bx<w-(x1-x-1)): continue
            q=np.s_[by-(y-y0):by+(y1-y),bx-(x-x0):bx+(x1-x)]
            if v: A2,o2=A[(slice(None),)+q],ok[q]; A2=K.turn(A2,v) if (y1-y0==2*PR+1 and x1-x0==2*PR+1) else A2; o2=K.turn(o2,v) if (y1-y0==2*PR+1 and x1-x0==2*PR+1) else o2
            else: A2,o2=A[(slice(None),)+q],ok[q]
            if o2.mean()<.995: continue
            e=float((((A2-C[(slice(None),)+sl])**2*wz).sum(0)/wz.sum())[have].mean()) if have.sum()>30 else 0.; best.append((e,b,A2))
            if len(best)>=(22 if have.any() else 3): break
        if not best: continue
        best.sort(key=lambda a:a[0]); e,b,A2=best[int(r.integers(min(3,len(best))))]; g=np.ones(have.shape,bool); T1,g1=sew(C[(slice(None),)+sl].copy(),have.copy(),A2.astype(f4),g,cst[sl]); C[(slice(None),)+sl]=T1; got[sl]=g1; use[b]=use.get(b,0)+1
    n=max(1,sum(use.values())); pc=D.z['piece']; per={}
    for b,k in use.items(): per[pc[b]]=per.get(pc[b],0)+k/n
    n_=G(got.astype(f4),3.)+1e-3; C=np.where(got[None],C,np.stack([G(a*got,3.) for a in C])/n_[None]).astype(f4); T=S.slid(C,(ff-Z0).astype(f4)); T=L.refit(T,ff,*L.about(K.sheet(np.clip(T,1,255),ff),m&got),lv0(D,j,ff)[0],lv0(D,j,ff)[1]) if m.any() else T
    return np.where(got[None],T,0).astype(f4),got&me,f'{n} patches, {len(per)} pieces, most {max(per.values()):.2f}'
def lv0(D,j,ff):
    """greys and grain of piece j's own ink at home"""
    X,R=D.get(j)[:2]; return L.about(K.sheet(X.astype(f4),ff),(R==1)&(X>0).all(0))
def fuse(T,T2,c,ff,m):
    """NEW INK, second way: of two inks the stronger feature stays, size by size and spot by spot (a sum wears every feature down); the choice changes smoothly over some spots of that size; then greys and grain as before"""
    n=G(c.astype(f4),3.)+1e-3; nf=lambda V:np.where(c[None],V,np.stack([G(a*c,3.) for a in V])/n[None]).astype(f4); a,b=nf(T),nf(T2); A,la=L.bands(a); B_,lb=L.bands(b); W=.5*(la+lb); l1=M5.at(ff,M5.levels(a,ff,m)); l2=M5.at(ff,M5.levels(b,ff,m)); W=.5*(l1+l2)+np.sqrt(.5)*((la-l1)+(lb-l2))
    for p,q,sg in zip(A,B_,(1.2,2.,4.,8.)):
        ep,eq=(np.stack([G(v,sg) for v in (u*u)]) for u in (p,q)); ep=(ep[np.r_[0,0:16]]+ep+ep[np.r_[1:17,16]])/3; eq=(eq[np.r_[0,0:16]]+eq+eq[np.r_[1:17,16]])/3; d=np.log(ep+.1)-np.log(eq+.1); v=1/(1+np.exp(-4*d)); W=W+(v*p+(1-v)*q)/np.sqrt(v*v+(1-v)**2)**.5
    for _ in range(2): l,E=L.about(K.sheet(np.clip(W,1,255),ff),m); lt,Et=L.about(K.sheet(np.clip(a,1,255),ff),m); W=L.refit(W,ff,l,E,lt,Et)
    return np.where(c[None],W,0).astype(f4)
'''
assert "def quilt(" not in s
s=s.replace("WP=float(os.environ.get('WP',4))",new+"WP=float(os.environ.get('WP',4))",1)
i=s.rindex("def make(kind,tag"); h,t=s[:i],s[i:]
t=t.replace("if kind=='new':","if kind in ('new','fuse'):").replace("T=add(T,T2,c1,ff,m&c1); got=c1","T=(add if kind=='new' else fuse)(T,T2,c1,ff,m&c1); got=c1")
a="            if kind=='bent': T=bent(T,got,ff,m&got,r); src.append('bent')\n"; assert t.count(a)==1
t=t.replace(a,a+"            if kind=='quilt':\n                T,got,w_=quilt(D,j,dil(me,OUT+3)&full,m,ff,lv,E,r,[b for b in D.who if pc[b]!=pc[j] and D.z['par'][b]*D.z['par'][j]>-.02]); src=[f'frame {j}',f'outline {ol}',w_]\n                if (m&~got).sum()>.03*m.sum(): continue\n")
s=h+t; open(p,'w').write(s); import ast; ast.parse(s); print('ok')

"""lay3.py : ink made for PHerc 0211 out of its own strokes (the test page). New against shape.py: every patch and every bare place is measured against ITS OWN surroundings (greys by depth, grain by size and depth), so what goes over is the ink's own difference;
the bare place is not drawn by lot but the one of all whole places of the ground that is most like the papyrus round the stroke; and new ink (MIXED): the fine pattern of one piece over the coarse one of another, no px is a copy.
 lay3.py ground | lay3.py make KIND TAG PART OF SEED [PLACE donors and frames from this place alone]"""
import sys,os,time; sys.path[:0]=['LABS/sameink']; import same as S,numpy as np,cv2,seam as SE,home as HO; K,G=S.K,S.G; f4=np.float32; B='DISK/Prizes/SAMEINK/B211/'; DS=K.DS; SG=(.8,1.6,3.2,6.4); u8=lambda a:np.clip(np.rint(a),1,255).astype(np.uint8); EL=lambda n:cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*n+1,)*2)
OUT=int(os.environ.get('OUT',5)); INN=int(os.environ.get('INN',2)); CLIP=float(os.environ.get('CLIP',1.6)); GRP=[slice(0,4),slice(4,7),slice(7,10),slice(10,13)]
def bands(V): L=[V]+[np.stack([G(a,s) for a in V]) for s in SG]; return [a-b for a,b in zip(L[:-1],L[1:])],L[-1]
def about(P,m):
    """greys by depth and grain by size and depth over the px m of a stack along its face"""
    q=np.broadcast_to(m,P.shape); X=np.where(q,P,(P*q).sum((1,2),keepdims=True)/max(1,m.sum())); b,_=bands(X.astype(f4)); e=cv2.erode(m.astype(np.uint8),np.ones((3,3),np.uint8))>0; return X[:,m].mean(1),np.stack([np.log((a[:,e]**2).mean(1)+.05) for a in b])          # [13], [4 sizes, 13 depths]
def vec(lv,E,par,ro): return np.r_[[lv[g].mean() for g in GRP],np.concatenate([[E[b,g].mean() for g in GRP] for b in range(4)]),par,ro]
def rough(f,fs,k): return float(np.log(np.sqrt(((f-fs)[k]**2).mean())+.05))
def ground():
    g='DISK/Prizes/OWNINK/ground0211/'; v=np.load(g+'v.npy',mmap_mode='r'); b=np.load(g+'b0.npy',mmap_mode='r'); n=len(np.load(g+'at.npy')); O=dict(tile=[],y=[],x=[],q=[]); X_=[];F_=[];M_=[]; bx=lambda a,n:cv2.boxFilter(a.astype(np.float64),-1,(n,n),normalize=False,borderType=cv2.BORDER_CONSTANT)
    for j in range(n):
        w,r=divmod(j,16); y,x=256*(r//4),256*(r%4); X=np.asarray(v[w][:,y:y+256,x:x+256]); ok=(X.min(0)>0)&(np.asarray(b[w][y:y+256,x:x+256])==0); f,k=K.face(X); k&=ok; fs=K.smooth(f,k); P=K.sheet(X,fs); Pm=(P*k).sum((1,2),keepdims=True)/max(1,k.sum()); bd,_=bands(np.where(k,P,Pm).astype(f4)); c=80; t=len(X_); any_=False
        gap128=bx(~ok,128); gap160=bx(~ok,160); nk=bx(k,112)+1e-6; lv=np.stack([bx(p*k,112)/nk for p in P]); E=np.log(np.stack([[bx((a*a)*k,112)/nk for a in q] for q in bd])+.05); ro=np.log(np.sqrt(bx(np.where(k,(f-fs)**2,0),112)/nk)+.05); L=G(np.where(k,P,Pm)[4:7].mean(0),1.); gy,gx=np.gradient(L); a_,b_=bx(gy*gy*k,112)/nk,bx(gx*gx*k,112)/nk; pr=(a_-b_)/(a_+b_+1e-6); face=bx(k,112)/112**2
        for yy in range(0,97,8):
            for xx in range(0,97,8):
                cy,cx=yy+c,xx+c
                if gap128[cy,cx]>.01*128*128 or gap160[cy,cx]>.08*160*160 or face[cy,cx]<.7: continue
                O['tile'].append(t); O['y'].append(yy); O['x'].append(xx); O['q'].append(vec(lv[:,cy,cx],E[:,:,cy,cx],pr[cy,cx],ro[cy,cx])); any_=True
        if any_: X_.append(X); F_.append(fs.astype(f4)); M_.append(ok)
    np.savez(B+'GROUND3.npz',V=np.stack(X_),f=np.stack(F_),ok=np.stack(M_),tile=np.array(O['tile']),y=np.array(O['y']),x=np.array(O['x']),q=np.stack(O['q']).astype(f4)); print('ground: tiles with whole places',len(X_),'of',n,', places',len(O['y']),flush=True)
HG=[slice(0,4),slice(4,8),slice(8,13)]
def fields(P):
    """what the papyrus is like beyond greys and grain: per place products whose means give peaks, lean and run of the pattern and how alike neighbouring layers are"""
    F=np.stack([a-G(a,1.5) for a in P]); H=np.stack([G(a,1.5)-G(a,5.) for a in P]); gy=lambda A:np.diff(A,axis=1,append=A[:,-1:])**2; gx=lambda A:np.diff(A,axis=2,append=A[:,:,-1:])**2; n2=lambda A:np.concatenate([A[2:]*A[:-2],A[-2:]*A[-4:-2]]); o=[]
    for g in HG: o+=[(F[g]**2).mean(0),(F[g]**4).mean(0),(H[g]**2).mean(0),(H[g]**3).mean(0),(H[g]**4).mean(0),gy(F)[g].mean(0),gx(F)[g].mean(0),gy(H)[g].mean(0),gx(H)[g].mean(0),n2(F)[g].mean(0),n2(H)[g].mean(0)]
    return np.stack(o)
def kinds(m):
    """means of fields() [33, ...] -> [21, ...] measures"""
    o=[]
    for k in range(3): a=m[11*k:11*k+11]+1e-3; o+=[np.log(a[1]/a[0]**2),a[3]/np.abs(a[2])**1.5,np.log(np.abs(a[4])/a[2]**2),np.log(np.abs(a[6]/a[5])),np.log(np.abs(a[8]/a[7])),a[9]/a[0],a[10]/a[2]]
    return np.stack(o)
def ground4():
    z=np.load(B+'GROUND3.npz'); g={k:z[k] for k in z.files}; n=(112,112); bx=lambda a:cv2.boxFilter(a.astype(np.float64),-1,n,normalize=False,borderType=cv2.BORDER_CONSTANT); Q=[]
    for V,f,ok in zip(g['V'],g['f'],g['ok']): P=K.sheet(V,np.where(ok&(f>1),f,f[ok].mean())); P=np.where(ok,P,(P*ok).sum((1,2),keepdims=True)/ok.sum()).astype(f4); w=bx(ok)+1e-6; Q.append(kinds(np.stack([bx(a*ok)/w for a in fields(P)])))
    Q=np.stack(Q); np.savez(B+'GROUND4.npz',q4=Q[g['tile'],:,g['y']+80,g['x']+80].astype(f4)); print('ground4',Q.shape)
def kinds_of(X,f,m):
    P=K.sheet(X,f); P=np.where(m,P,(P*m).sum((1,2),keepdims=True)/max(1,m.sum())).astype(f4); return kinds(fields(P)[:,m].mean(1))
class Donors:
    def __init__(s,place=None):
        z=np.load(B+'D.npz'); s.z={k:z[k] for k in z.files}; s.V=np.load(B+'V.npy',mmap_mode='r'); s.R=np.load(B+'R.npy',mmap_mode='r'); s.who=np.flatnonzero(np.char.startswith(s.z['place'].astype(str),place)) if place else np.arange(len(s.R)); s.c={}
    def get(s,i):
        if i not in s.c:
            X=np.asarray(s.V[i]); R=np.asarray(s.R[i]); f=s.z['f'][i]; P=K.sheet(X,f); fr,k=K.face(X,8.); b=(R==2)&k&(X>0).all(0); lv,E=about(P,b); q=vec(lv,E,K.fibres(P,b),rough(fr,f,b)); s.c[i]=(X,R,f,lv,E,q)
        return s.c[i]
def refit(A,f,lv,E,lv1,E1,m=None):
    """A lies along face f; its own surroundings have lv, E -> greys and grain as if they had lv1, E1"""
    z=np.arange(len(A),dtype=f4)[:,None,None]; u=np.clip(f[None]-z,DS[0],DS[-1]); b,lo=bands(A.astype(f4)); W=lo+np.interp(u,DS,lv1-lv).astype(f4)
    for i in range(4): g=np.clip(np.exp((E1[i]-E[i])/2),1/CLIP,CLIP); W=W+b[i]*np.interp(u,DS,g).astype(f4)
    return W.astype(f4)
HW=float(os.environ.get('HW',.7))
def host(gr,q,used,r,best=6,skip=(),q4=None):
    sd=gr['q'].std(0)+1e-3; w=np.r_[np.full(4,1.),np.full(16,1.),2.,2.]; d=(((gr['q']-q)/sd*w)**2).sum(1); d=d+(HW*np.clip((gr['q4']-q4)/(gr['q4'].std(0)+1e-3),-4,4)**2).sum(1) if q4 is not None and 'q4' in gr else d+6.*np.array([used.get(int(t),0) for t in gr['tile']]); d=np.where(np.isin(gr['tile'],list(skip)),1e9,d); i=np.argsort(d); pick=[]; seen=set()
    for j in i:
        if int(gr['tile'][j]) in seen: continue
        seen.add(int(gr['tile'][j])); pick.append(int(j))
        if len(pick)>=best: break
    j=pick[int(r.integers(len(pick)))]; used[int(gr['tile'][j])]=used.get(int(gr['tile'][j]),0)+1; return j
def place(gr,j): t,y,x=int(gr['tile'][j]),int(gr['y'][j]),int(gr['x'][j]); s=np.s_[y:y+160,x:x+160]; return gr['V'][t][:,y:y+160,x:x+160],gr['f'][t][s],gr['ok'][t][s]
def bend(H,fh,ok,f): return S.slid(np.where(H>0,H,H[H>0].mean() if (H>0).any() else 1).astype(f4),(f-fh).astype(f4))
def prepared(gr,j,i,D):
    """the bare place j in the frame of donor i"""
    X,R,f,lv,E,q=D.get(i); H,fh,ok=place(gr,j); ff=HO.full(np.where(f>1,f,0),(X>0).all(0)&(f>1),9.); fh=HO.full(np.where(ok,fh,0),ok,9.); A=bend(H,fh,ok,ff); P=K.sheet(np.clip(A,1,255),ff); l0,E0=about(P,ok); return np.where(ok[None],refit(A,ff,l0,E0,lv,E),A),ff,ok
def patches(m,i,D,r,ok_j,most=7,least=.45):
    """outline m filled with ink of other pieces, in the frame of donor i"""
    X,R,f,lv,E,q=D.get(i); ff=HO.full(np.where(f>1,f,0),(X>0).all(0)&(f>1),9.); T=np.zeros((17,)+m.shape,f4); got=np.zeros_like(m); z=np.arange(17,dtype=f4)[:,None,None]; want=cv2.dilate(m.astype(np.uint8),EL(OUT))>0; n=0; from_=[]
    sc=[]
    for j in ok_j:
        Xj,Rj,fj,lj,Ej,qj=D.get(j); ink=cv2.erode((Rj==1).astype(np.uint8),np.ones((3,3),np.uint8))>0
        for t in ((0,1,2,3) if len(ok_j)<400 else (int(r.integers(4)),)): c,dy,dx=K.cover(want,K.turn(ink,t)); sc.append((c-.04*float(np.abs(Ej-E).mean())+.05*r.random(),j,t))
    sc.sort(key=lambda a:-a[0])
    for c0,j,t in sc[:60]:
        left=want&~got
        if left.sum()<max(40,.02*want.sum()) or n>=most: break
        Xj,Rj,fj,lj,Ej,qj=D.get(j); tr=lambda A:K.turn(A,t); ink=tr(cv2.erode((Rj==1).astype(np.uint8),np.ones((3,3),np.uint8))>0); c,dy,dx=K.cover(left,ink)
        if c<(.2 if n else least): continue
        P=lambda A,fl=0:K.put(A,dy,dx,m.shape,fl); XX=P(tr(Xj)).astype(f4); I=P(ink); fp=P(tr(fj)); ok=(XX>0).all(0)&(fp>1); g=I&ok&want
        if g.sum()<150: continue
        fp=HO.full(np.where(ok,fp,0),ok,5.); A=S.slid(np.where(ok[None],XX,XX.mean((1,2),keepdims=True)),(ff-fp).astype(f4)); A=refit(A,ff,lj,Ej,lv,E)
        if not n: T[:,g]=A[:,g]; got|=g
        else:
            both=g&got; new=g&~got
            if both.sum()>60: d=cv2.distanceTransform((~new).astype(np.uint8),cv2.DIST_L2,5); w=np.exp(-.5*((ff[None]-z-1.5)/3.)**2); cost=G((np.abs(T-A)*w).sum(0)/w.sum(0),.8)+1; q_=SE.cutmask(np.where(both,cost,1.),new,~g|(got&(d>8))); q_=(q_&g)|new
            else: q_=new
            b=G(q_.astype(f4),.7)*g; b=np.where(got,b,q_.astype(f4)); T=np.where((got|q_)[None],b[None]*A+(1-b[None])*T,T); got|=q_
        n+=1; from_.append((int(j),int(t)))
    return T,got,from_
def single(m,i,D,r,ok_j,least=.55,top=4):
    """no seam inside: the outline is cut to where ONE other piece has ink. All of that piece's own columns there, with its own rim -> stack in frame i, known bool, new outline, source"""
    X,R,f,lv,E,q=D.get(i); ff=HO.full(np.where(f>1,f,0),(X>0).all(0)&(f>1),9.); sc=[]
    for j in ok_j:
        Rj=D.get(j)[1]; ink=cv2.erode((Rj==1).astype(np.uint8),np.ones((3,3),np.uint8))>0; Ej=D.get(j)[4]
        for t in range(4): c,dy,dx=K.cover(m,K.turn(ink,t)); sc.append((c-.10*float(np.abs(Ej-E).mean())-.004*float(np.abs(D.get(j)[3]-lv).mean()),c,j,t,dy,dx))
    sc=[a for a in sorted(sc,key=lambda a:-a[0]) if a[1]>=least][:top]
    for k in r.permutation(len(sc)):
        _,c,j,t,dy,dx=sc[k]; Xj,Rj,fj,lj,Ej,qj=D.get(j); tr=lambda A:K.turn(A,t); P=lambda A:K.put(A,dy,dx,m.shape,0); XX=P(tr(Xj)).astype(f4); fp=P(tr(fj)); ok=(XX>0).all(0)&(fp>1); ink=P(tr(cv2.erode((Rj==1).astype(np.uint8),np.ones((3,3),np.uint8))))>0; m1=K.whole(m&ink&ok,500); m1=cv2.morphologyEx(m1.astype(np.uint8),cv2.MORPH_CLOSE,EL(3))>0
        if m1.sum()<max(700,.5*m.sum()): continue
        fp=HO.full(np.where(ok,fp,0),ok,5.); A=S.slid(np.where(ok[None],XX,XX.mean((1,2),keepdims=True)),(ff-fp).astype(f4)); return refit(A,ff,lj,Ej,lv,E),ok,m1,(int(j),int(t))
    return None
RIME=[float(v) for v in os.environ.get('RIME','0,0,0,.6').split(',')]
def edge(T,got,P0,m,ff):
    inn=cv2.distanceTransform(m.astype(np.uint8),cv2.DIST_L2,5); out=cv2.distanceTransform((~m).astype(np.uint8),cv2.DIST_L2,5); z=np.arange(17,dtype=f4)[:,None,None]; w=np.exp(-.5*((ff[None]-z-1.5)/3.)**2); A=np.where(got[None],T,P0); cost=G((np.abs(A-P0)*w).sum(0)/w.sum(0),.8)+1.; inner=(inn>INN)&got; outer=(out>=OUT)|(~got); q=SE.cutmask(np.where(got,cost,400.),inner&~outer,outer)&got; b=q.astype(f4)
    k=G(got.astype(f4),2.)[None]+1e-3; A=np.where(got[None],T,np.stack([G(a*got,2.) for a in T])/k*np.clip(k*3,0,1)+P0*(1-np.clip(k*3,0,1))); L,l4=bands(A.astype(f4)); P,p4=bands(P0.astype(f4)); W=0
    for a,c,x,e in zip(L,P,(.5,.7,1.1,1.8),RIME): v=G(b,x)[None]; W=W+(v*a+(1-v)*c)/np.sqrt(v*v+(1-v)**2)**e          # two papyri mixed have weaker grain than either: brought back to full strength
    v=G(b,2.2)[None]; return W+v*l4+(1-v)*p4,q
def outline(R):
    m=K.whole(R==1,400); m[:20]=m[-20:]=False; m[:,:20]=m[:,-20:]=False; m=K.whole(m,400); return cv2.dilate(m.astype(np.uint8),EL(2))>0
def make(kind,tag,part,of,seed,place_=None,per=None):
    t0=time.time(); z=np.load(B+'GROUND3.npz'); gr={k:z[k] for k in z.files}; D=Donors(place_); r=np.random.default_rng([seed,part]); O={k:[] for k in ('real','ours','twin','prep')}; M=[]; M0=[]; I=[]; SRC=[]; used={}; who=D.who[part::of]
    for i in who[:per]:
        X,R,f,lv,E,q=D.get(i); m=outline(R); m0=m
        if m.sum()<700: continue
        j=host(gr,q,used,r); P0,ff,ok=prepared(gr,j,i,D); pc=D.z['piece']; oth=[int(a) for a in D.who if pc[a]!=pc[i] and D.z['par'][a]*D.z['par'][i]>-.02]
        if not (ok|~(cv2.dilate(m.astype(np.uint8),EL(8))>0)).all(): 
            hit=False
            for _ in range(5):
                j=host(gr,q,used,r,best=20); P0,ff,ok=prepared(gr,j,i,D)
                if (ok|~(cv2.dilate(m.astype(np.uint8),EL(8))>0)).all(): hit=True; break
            if not hit: continue
        if kind=='moved': Xf=X.astype(f4); g=(cv2.dilate(m.astype(np.uint8),EL(12))>0)&(X>0).all(0); w,_=HO.join(P0,X,m,lo=3,hi=10,f=ff); fr=[(int(i),0)]
        elif kind in ('cut','mix'):
            a=single(m,i,D,r,oth)
            if a is None: continue
            T,got,m,src=a; fr=[src]
            if kind=='mix':
                b=single(m,i,D,r,[c for c in oth if pc[c]!=pc[src[0]]],least=.7,top=6)
                if b is None: continue
                T2,g2,m,s2=b; both=got&g2; fill=lambda A,g:np.where(g[None],A,(A*g).sum((1,2),keepdims=True)/max(1,g.sum())).astype(f4); a_,_=bands(fill(T,both)); b_,lb=bands(fill(T2,both)); T=a_[0]+a_[1]+b_[2]+b_[3]+lb; got=both; fr=fr+[(-1,-1),s2]
            w,_=edge(T,got&(cv2.dilate(m.astype(np.uint8),EL(OUT+3))>0),P0,m,ff)
        else:
            T,got,fr=patches(m,i,D,r,oth)
            if (got&m).sum()<.95*m.sum(): continue
            if kind=='mixed':
                left=[a for a in oth if pc[a] not in {pc[b] for b,_ in fr}]; T2,got2,fr2=patches(m,i,D,r,left)
                if (got2&got&m).sum()<.95*m.sum(): continue
                both=got&got2; fill=lambda A,g:np.where(g[None],A,(A*g).sum((1,2),keepdims=True)/max(1,g.sum())).astype(f4); a,la=bands(fill(T,both)); b,lb=bands(fill(T2,both)); T=np.where(both[None],a[0]+a[1]+b[2]+b[3]+lb,0); got=both; fr=fr+[(-1,-1)]+fr2
            w,_=edge(T,got,P0,m,ff)
        j2=host(gr,q,used,r,best=8,skip=(int(gr['tile'][j]),)); P1,_,ok1=prepared(gr,j2,i,D); tw,_=edge(P1,(cv2.dilate(m.astype(np.uint8),EL(OUT))>0)&ok1,P0,m,ff); hole=lambda V:np.where(ok[None],u8(V),0)
        for k,V in (('real',X),('ours',hole(w)),('twin',hole(tw)),('prep',hole(P0))): O[k].append(V[:16,16:144,16:144].astype(np.uint8))
        M.append(m[16:144,16:144]); M0.append(m0[16:144,16:144]); I.append((int(i),int(j),int(j2),len([a for a in fr if a[0]>=0]))); SRC.append('+'.join(f'{a}.{t}' for a,t in fr))
    np.savez(f'{B}{tag}_{part}.npz',mask=np.stack(M),mask0=np.stack(M0),info=np.array(I),sources=np.array(SRC),piece=D.z['piece'][[a[0] for a in I]],place=D.z['place'][[a[0] for a in I]],**{k:np.stack(v) for k,v in O.items()}); print(tag,part,len(M),'of',len(who[:per]),'places, patches',round(float(np.mean([a[3] for a in I])),1),'tiles',len(used),round(time.time()-t0),'s',flush=True)
if __name__=='__main__':
    a=sys.argv
    if a[1]=='ground': ground()
    elif a[1]=='ground4': ground4()
    else: make(a[2],a[3],int(a[4]),int(a[5]),int(a[6]),a[7] if len(a)>7 and a[7]!='all' else None,int(a[8]) if len(a)>8 else None)

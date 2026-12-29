"""lay7.py : as lay6, but the outline is cut out of the packs' own label maps at any place, so that strokes run through the window and out of it, as writing does (islands scored lower).
lay6.py : lay5 with strokes of REAL SIZE. A new outline as large as a real stroke; the main piece of ink stays untouched where it lies, what it can't cover is filled with one or two more pieces, brought into its frame and sewn on band by band (every pattern size over its own width, brought back to full strength), so that no seam stays.
Also the rest of the main piece's own neighbours: none. The papyrus is fitted on the same px as the ink's home (prep2).
 lay6.py make KIND(full|new) TAG PART OF SEED PLACE [PER]     full = as above | new = NEW INK everywhere: every spot is the sum of two pieces (weights A, sqrt(1-A^2))"""
import sys,os,time; sys.path[:0]=['LABS/sameink/ink211']; import lay3n as L,lay5 as M5,numpy as np,cv2,seam as SE; K,G,HO,S,f4,B,EL,DS=L.K,L.G,L.HO,L.S,np.float32,L.B,L.EL,L.DS; OUT=L.OUT; AL=float(os.environ.get('A',.8)); dil=lambda m,n:cv2.dilate(m.astype(np.uint8),EL(n))>0; W0=int(os.environ.get('W',10)); er=lambda R:dil(R==1,W0) if W0 else cv2.erode((R==1).astype(np.uint8),np.ones((3,3),np.uint8))>0          # halo.py: at home the ink reaches further than its label (the net still answers .59 at 14 px outside); so a piece counts with W0 px round its label
def sew(T,got,A,g,ff):
    """A (known where g) joined to T (known where got): cheapest cut in the overlap, then band by band"""
    new=g&~got; both=g&got
    if both.sum()>80: z=np.arange(17,dtype=f4)[:,None,None]; d=cv2.distanceTransform((~new).astype(np.uint8),cv2.DIST_L2,5); w=np.exp(-.5*((ff[None]-z-1.5)/3.)**2); cost=G((np.abs(T-A)*w).sum(0)/w.sum(0),.8)+1; q=SE.cutmask(np.where(both,cost,1.),new,~g|(got&(d>9))); q=(q&g)|new
    else: q=new
    al=got|g; near=lambda V,k:(lambda c:np.where(k[None],V,np.stack([G(a*k,2.5) for a in V])/c[None]))(G(k.astype(f4),2.5)+1e-3); Ta,Aa=near(T,got),near(A,g); a,la=L.bands(np.where(al[None],Aa,0).astype(f4)); c,lc=L.bands(np.where(al[None],Ta,0).astype(f4)); W=0; b=q.astype(f4)
    for p,o,x,e in zip(a,c,(.5,.8,1.4,2.4),L.RIME): v=G(b,x)[None]; W=W+(v*p+(1-v)*o)/np.sqrt(v*v+(1-v)**2)**e
    v=G(b,3.2)[None]; W=W+v*la+(1-v)*lc; far=(cv2.distanceTransform((~q).astype(np.uint8),cv2.DIST_L2,5)>8); return np.where(al[None],np.where((far&got)[None],T,W),0).astype(f4),al
def frame(D,j,b,v,dy,dx,ff,lv,E,shape):
    """piece b, flipped by v and put in place, in the frame of piece j -> stack, valid, sure ink"""
    Xb,Rb,fb,lb,Eb,_=D.get(b); P=lambda A:K.put(K.turn(A,v),dy,dx,shape,0); XX=P(Xb).astype(f4); fp=P(fb); ok=(XX>0).all(0)&(fp>1); I=P(er(Rb))&ok; fp=HO.full(np.where(ok,fp,0),ok,5.); A=S.slid(np.where(ok[None],XX,XX.mean((1,2),keepdims=True)),(ff-fp).astype(f4)); A=L.refit(A,ff,lb,Eb,lv,E)
    h0,k0=M5.hp(XX); h1,k1=M5.hp(A); a,b_=h0[k0&I],h1[k1&I]          # bending smooths the surface: its own roughness is given back
    if len(a)>200 and len(b_)>200 and M5.HR>0: A=S.slid(A,((float(np.clip(np.clip(a,-5,5).std()/max(np.clip(b_,-5,5).std(),.05),1.,2.2))-1)*np.clip(h1,-5,5)*ok).astype(f4))
    return A,ok,I
_C={}
def cover_by(D,left,pool,E,r,least,top=5):
    """which other pieces cover the open part best (all shifts and flips at once, their spectra kept)"""
    if id(D) not in _C: ks=[(int(b),v) for b in D.who for v in range(4)]; _C[id(D)]=(ks,np.stack([np.fft.rfft2(K.turn(er(np.asarray(D.R[b])),v)[::2,::2].astype(f4),s=(160,160)).astype(np.complex64) for b,v in ks]),np.array([b for b,v in ks]))
    ks,F,who=_C[id(D)]; pool=set(int(b) for b in pool); i=np.flatnonzero([b in pool for b in who])
    if not len(i): return []
    o=left[::2,::2].astype(f4); c=np.fft.irfft2(F[i]*np.conj(np.fft.rfft2(o,s=(160,160)).astype(np.complex64)),s=(160,160)).reshape(len(i),-1); k=c.argmax(1); val=c[np.arange(len(i)),k]/max(1.,o.sum()); sc=[]
    for n,q,w in zip(i,k,val):
        y,x=divmod(int(q),160); y,x=(int(t-160 if t>=80 else t) for t in (y,x)); b,vv=ks[n]; sc.append((float(w)-.08*float(np.abs(D.get(b)[4]-E).mean()),float(w),b,vv,2*y,2*x))
    return [a for a in sorted(sc,key=lambda a:-a[0]) if a[1]>=least][:top]
HS=float(os.environ.get('HS',0))
WP=float(os.environ.get('WP',4)); WS=float(os.environ.get('WS',13))
def bent(T,c,ff,m,r):
    """the ink's pattern bent: every column moves sideways along a smooth field drawn by lot (WP px in the mean, changing over some WS px), its surface goes along; then greys and grain as before. Nothing sharp is mixed or averaged, yet no spot keeps its neighbours' distances"""
    h,w=c.shape; y,x=np.indices((h,w)).astype(f4); f=[G(r.normal(size=(h,w)).astype(f4),WS) for _ in range(2)]; f=[WP*a/a.std()/1.41 for a in f]; n=G(c.astype(f4),3.)+1e-3; nf=lambda V:np.where(c[None],V,np.stack([G(a*c,3.) for a in V])/n[None]).astype(f4); a=nf(T); my,mx=np.clip(y+f[0],0,h-1),np.clip(x+f[1],0,w-1); W=np.stack([cv2.remap(q,mx,my,cv2.INTER_LANCZOS4,borderMode=cv2.BORDER_REFLECT) for q in a]); W=S.slid(W,(ff-cv2.remap(ff.astype(f4),mx,my,cv2.INTER_LINEAR)).astype(f4)); ok=cv2.remap(c.astype(f4),mx,my,cv2.INTER_LINEAR)>.6
    for _ in range(2): l,E=L.about(K.sheet(np.clip(W,1,255),ff),m); lt,Et=L.about(K.sheet(np.clip(a,1,255),ff),m); W=L.refit(W,ff,l,E,lt,Et)
    return np.where(c[None],W,0).astype(f4)
def add(T,T2,c,ff,m):
    """NEW INK: two inks added with weights A and B = sqrt(1-A^2) round their mean at every depth. First their surfaces are added the same way and both are moved, column by column, onto the new one: else every column would have two half surfaces and nothing sharp"""
    be=float(np.sqrt(1-AL*AL)); n=G(c.astype(f4),3.)+1e-3; nf=lambda V:np.where(c[None],V,np.stack([G(a*c,3.) for a in V])/n[None]).astype(f4); a,b=nf(T),nf(T2); (h1,k1),(h2,k2)=M5.hp(a),M5.hp(b); h1,h2=(G((np.clip(h,-3,3)*k).astype(f4),HS or 1.) for h,k in ((h1,k1),(h2,k2))); h=AL*h1+be*h2; a,b=(S.slid(a,(h-h1).astype(f4)),S.slid(b,(h-h2).astype(f4))) if HS>0 else (a,b); l1,l2=M5.at(ff,M5.levels(a,ff,m)),M5.at(ff,M5.levels(b,ff,m)); W=np.where(c[None],AL**2*l1+be**2*l2+AL*(a-l1)+be*(b-l2),0).astype(f4); W=nf(W)
    for _ in range(2): l,E=L.about(K.sheet(np.clip(W,1,255),ff),m); lt,Et=L.about(K.sheet(np.clip(nf(T),1,255),ff),m); W=L.refit(W,ff,l,E,lt,Et)          # greys and grain of the first piece's ink
    return np.where(c[None],W,0).astype(f4)
E0='LABS/checks/work/runon/child/'
SZ=[float(v) for v in os.environ.get('SIZE','.85,1.35').split(',')]
class Shapes:
    """outlines: any 160 x 160 px cut of the teaching place's own label maps, flipped; never where the piece itself lies (searched at half size)"""
    def __init__(s,place):
        s.p=place; b=np.load(E0+place+'/b0.npy',mmap_mode='r'); s.L=[(w,cv2.dilate((np.asarray(b[w])==1).astype(np.uint8),EL(2)).astype(f4)) for w in range(len(b)) if (np.asarray(b[w])==1).sum()>3000]; h=[cv2.resize(a,(512,512),interpolation=cv2.INTER_AREA) for w,a in s.L]; s.F=[np.fft.rfft2(a,s=(640,640)) for a in h]; s.A=[(lambda I:I[80:,80:]-I[:-80,80:]-I[80:,:-80]+I[:-80,:-80])(np.pad(a.astype(np.float64).cumsum(0).cumsum(1),((1,0),(1,0)))) for a in h]
    def like(s,I,own,r,lo=.42,hi=.72):
        i2=cv2.resize(I.astype(f4),(80,80),interpolation=cv2.INTER_AREA); n=i2.sum(); o=[]
        for u in range(4):
            K_=np.conj(np.fft.rfft2(K.turn(i2,u),s=(640,640)))
            for (w,La),F,A in zip(s.L,s.F,s.A):
                c=np.fft.irfft2(F*K_,s=(640,640))[:433,:433]; iou=c/(A+n-c+1); ok=(iou>lo)&(iou<hi)&(A>SZ[0]*n)&(A<SZ[1]*n)
                if own[0]==w: y,x=own[1]//2,own[2]//2; ok[max(0,y-75):y+75,max(0,x-75):x+75]=False
                q=np.argwhere(ok[::3,::3])
                for y,x in (q[r.integers(len(q),size=3)]*3 if len(q) else []): o.append((float(iou[y,x]),w,2*int(y),2*int(x),u,La))
        if not o: return None
        i,w,y,x,u,La=o[int(r.integers(len(o)))]; return K.turn(La[y:y+160,x:x+160]>0,u),f'{s.p}|{w}|{y}|{x}.{u} ({i:.2f})'
def make(kind,tag,part,of,seed,place,per=None,step=1):
    t0=time.time(); z=np.load(B+'GROUND3.npz'); g={k:z[k] for k in z.files}; g['q4']=np.load(B+'GROUND4.npz')['q4']; D=L.Donors(place); SH=Shapes(place); r=np.random.default_rng([seed,part]); O={k:[] for k in ('real','ours','twin','none')}; M=[];M0=[];I=[];SRC=[];N=[]; used={}; pc=D.z['piece']; who=D.who[::step][part::of][:per]; PREP={'1':L.prepared,'2':M5.prep2}.get(os.environ.get('PREP','4'),M5.prep4)
    for j in who:
        j=int(j); X,R,f,lv,E,q=D.get(j); m0=L.outline(R)
        if m0.sum()<700: continue
        full=(X>0).all(0); Ij=er(R)&full; ff=HO.full(np.where(f>1,f,0),full&(f>1),9.); wn=D.z['win'][j].split('|'); done=None; q4=L.kinds_of(X,f,M5.around(R,full))
        for k in range(5):
            sh=SH.like(dil(R==1,2)&full,(int(wn[1]),int(wn[2]),int(wn[3])),r) if kind!='own' else ((cv2.dilate((R==1).astype(np.uint8),EL(2))>0),'own')
            if sh is None: break
            m,ol=sh; m=K.whole(m,600)&full; me=dil(m,W0) if W0 else m; want=dil(me,OUT+3)&full; core=dil(me,2)&full; T=np.where((Ij&want)[None],X,0).astype(f4) if kind!='own' else X.astype(f4); got=(Ij&want) if kind!='own' else full; src=[f'ink {j}',f'outline {ol}']; ps={pc[j]}; n=1
            while (core&~got).sum()>.03*core.sum() and n<5:
                left=core&~got; cb=cover_by(D,left,[b for b in D.who if pc[b] not in ps and D.z['par'][b]*D.z['par'][j]>-.02],E,r,.35 if n==1 else .15)
                if not cb: break
                _,cc,b,v,dy2,dx2=cb[int(r.integers(min(3,len(cb))))]; A,ok,I2=frame(D,j,b,v,dy2,dx2,ff,lv,E,m.shape); g2=I2&want
                if (g2&~got).sum()<50: break
                T,got=sew(T,got,A,g2,ff); ps.add(pc[b]); src.append(f'{b}.{v}'); n+=1
            m=K.whole(m&(cv2.morphologyEx(got.astype(np.uint8),cv2.MORPH_CLOSE,EL(2))>0),500)
            if m[16:144,16:144].sum()<1200 or (m&~got).sum()>.04*m.sum(): continue
            if kind=='new':
                T2=np.zeros_like(T); g2=np.zeros_like(got); n2=0; p2=set()
                while (dil(me,2)&full&~g2).sum()>.03*me.sum() and n2<6:
                    cb=cover_by(D,dil(me,2)&full&~g2,[b for b in D.who if pc[b] not in ps|p2 and D.z['par'][b]*D.z['par'][j]>-.02],E,r,.12)
                    if not cb: break
                    _,cc,b,v,dy2,dx2=cb[int(r.integers(min(2,len(cb))))]; A,ok,I2=frame(D,j,b,v,dy2,dx2,ff,lv,E,m.shape); gn=I2&want
                    if (gn&~g2).sum()<50: break
                    if n2==0: T2=np.where(gn[None],A,0).astype(f4); g2=gn
                    else: T2,g2=sew(T2,g2,A,gn,ff)
                    p2.add(pc[b]); src.append(f'+{b}.{v}'); n2+=1
                m=K.whole(m&(cv2.morphologyEx(g2.astype(np.uint8),cv2.MORPH_CLOSE,EL(2))>0),500)
                if m[16:144,16:144].sum()<1000: continue
                c1=got&g2; T=add(T,T2,c1,ff,m&c1); got=c1
            if kind=='bent': T=bent(T,got,ff,m&got,r); src.append('bent')
            done=(T,got,m,src,n,me&dil(got,2)); break
        if done is None: continue
        T,got,m,src,n,me=done; near=dil(me,6); near[:10]=near[-10:]=False; near[:,:10]=near[:,-10:]=False; i=L.host(g,q,used,r,q4=q4); P0,ff,ok=PREP(g,i,j,D); t=0
        while (P0 is None or not (ok|~near).all()) and t<10: i=L.host(g,q,used,r,best=20,q4=q4); P0,ff,ok=PREP(g,i,j,D); t+=1
        if P0 is None or not (ok|~near).all(): continue
        w,_=L.edge(T,got&dil(me,OUT+3),P0,me,ff); i2=i; tw=P0
        if os.environ.get('TWIN','1')=='1': i2=L.host(g,q,used,r,best=8,q4=q4,skip=(int(g['tile'][i]),)); P1,_,ok1=PREP(g,i2,j,D); P1=P0 if P1 is None else P1; tw,_=L.edge(P1,dil(me,OUT+3)&ok1,P0,me,ff)
        hole=lambda V:np.where(ok[None],L.u8(V),0); H=L.place(g,i)[0]; mm=lambda a:(lambda c:c)(a[16:144,16:144])
        for k,V in (('real',X),('ours',hole(w)),('twin',hole(tw)),('none',H)): O[k].append(V[:16,16:144,16:144].astype(np.uint8))
        M.append(mm(m)); M0.append(mm(cv2.dilate((R==1).astype(np.uint8),EL(2))>0)); I.append((j,int(i),int(i2))); SRC.append(' | '.join(src)+f' | place {i}'); N.append(n)
    np.savez(f'{B}{tag}_{part}.npz',mask=np.stack(M),mask0=np.stack(M0),info=np.array(I),sources=np.array(SRC),piece=pc[[a[0] for a in I]],place=D.z['place'][[a[0] for a in I]],**{k:np.stack(v) for k,v in O.items()}); print(tag,part,len(M),'of',len(who),'strokes; px',int(np.mean([a.sum() for a in M])),'real',int(np.mean([a.sum() for a in M0])),'pieces',round(float(np.mean(N)),1),'tiles',len(used),round(time.time()-t0),'s',flush=True)
if __name__=='__main__': a=sys.argv; make(a[2],a[3],int(a[4]),int(a[5]),int(a[6]),a[7],int(a[8]) if len(a)>8 and a[8]!='0' else None,int(a[9]) if len(a)>9 else 1)

"""lay6.py : lay5 with strokes of REAL SIZE. A new outline as large as a real stroke; the main piece of ink stays untouched where it lies, what it can't cover is filled with one or two more pieces, brought into its frame and sewn on band by band (every pattern size over its own width, brought back to full strength), so that no seam stays.
Also the rest of the main piece's own neighbours: none. The papyrus is fitted on the same px as the ink's home (prep2).
 lay6.py make KIND(full|new) TAG PART OF SEED PLACE [PER]     full = as above | new = NEW INK everywhere: every spot is the sum of two pieces (weights A, sqrt(1-A^2))"""
import sys,os,time; sys.path[:0]=['LABS/sameink/ink211']; import lay3 as L,lay5 as M5,numpy as np,cv2,seam as SE; K,G,HO,S,f4,B,EL,DS=L.K,L.G,L.HO,L.S,np.float32,L.B,L.EL,L.DS; OUT=L.OUT; AL=float(os.environ.get('A',.8)); er=lambda R:cv2.erode((R==1).astype(np.uint8),np.ones((3,3),np.uint8))>0; dil=lambda m,n:cv2.dilate(m.astype(np.uint8),EL(n))>0
def sew(T,got,A,g,ff):
    """A (known where g) joined to T (known where got): cheapest cut in the overlap, then band by band"""
    new=g&~got; both=g&got
    if both.sum()>80: z=np.arange(17,dtype=f4)[:,None,None]; d=cv2.distanceTransform((~new).astype(np.uint8),cv2.DIST_L2,5); w=np.exp(-.5*((ff[None]-z-1.5)/3.)**2); cost=G((np.abs(T-A)*w).sum(0)/w.sum(0),.8)+1; q=SE.cutmask(np.where(both,cost,1.),new,~g|(got&(d>9))); q=(q&g)|new
    else: q=new
    al=got|g; near=lambda V,k:(lambda c:np.where(k[None],V,np.stack([G(a*k,2.5) for a in V])/c[None]))(G(k.astype(f4),2.5)+1e-3); Ta,Aa=near(T,got),near(A,g); a,la=L.bands(np.where(al[None],Aa,0).astype(f4)); c,lc=L.bands(np.where(al[None],Ta,0).astype(f4)); W=0; b=q.astype(f4)
    for p,o,x,e in zip(a,c,(.5,.8,1.4,2.4),(0.,.3,.7,1.)): v=G(b,x)[None]; W=W+(v*p+(1-v)*o)/np.sqrt(v*v+(1-v)**2)**e
    v=G(b,3.2)[None]; W=W+v*la+(1-v)*lc; far=(cv2.distanceTransform((~q).astype(np.uint8),cv2.DIST_L2,5)>8); return np.where(al[None],np.where((far&got)[None],T,W),0).astype(f4),al
def frame(D,j,b,v,dy,dx,ff,lv,E,shape):
    """piece b, flipped by v and put in place, in the frame of piece j -> stack, valid, sure ink"""
    Xb,Rb,fb,lb,Eb,_=D.get(b); P=lambda A:K.put(K.turn(A,v),dy,dx,shape,0); XX=P(Xb).astype(f4); fp=P(fb); ok=(XX>0).all(0)&(fp>1); I=P(er(Rb))&ok; fp=HO.full(np.where(ok,fp,0),ok,5.); A=S.slid(np.where(ok[None],XX,XX.mean((1,2),keepdims=True)),(ff-fp).astype(f4)); return L.refit(A,ff,lb,Eb,lv,E),ok,I
def cover_by(D,left,pool,E,r,least,top=5):
    sc=[]
    for b in pool:
        Rb=er(np.asarray(D.R[b])); 
        for v in range(4): c,dy,dx=K.cover(left,K.turn(Rb,v)); sc.append((c-.08*float(np.abs(D.get(b)[4]-E).mean()),c,int(b),v,dy,dx))
    return [a for a in sorted(sc,key=lambda a:-a[0]) if a[1]>=least][:top]
def make(kind,tag,part,of,seed,place,per=None,step=1):
    t0=time.time(); z=np.load(B+'GROUND3.npz'); g={k:z[k] for k in z.files}; D=L.Donors(place); r=np.random.default_rng([seed,part]); O={k:[] for k in ('real','ours','twin','none')}; M=[];M0=[];I=[];SRC=[];N=[]; used={}; pc=D.z['piece']; OL={int(a):L.outline(np.asarray(D.R[a])) for a in D.who}; who=D.who[::step][part::of][:per]
    for j in who:
        j=int(j); X,R,f,lv,E,q=D.get(j); m0=OL[j]
        if m0.sum()<700: continue
        full=(X>0).all(0); Ij=er(R)&full; ff=HO.full(np.where(f>1,f,0),full&(f>1),9.); sc=[]
        for a in D.who:
            a=int(a)
            if pc[a]==pc[j] or not .8*m0.sum()<=OL[a].sum()<=1.35*m0.sum(): continue          # as large as this piece's own stroke
            for u in range(4): c,dy,dx=K.cover(K.turn(OL[a],u),Ij); sc.append((c,a,u,dy,dx))
        sc=[a for a in sorted(sc,key=lambda a:-a[0])[:12] if a[0]>.4]; done=None
        for k in r.permutation(len(sc))[:6]:
            c,a,u,dy,dx=sc[k]; m=K.put(K.turn(OL[a],u).astype(np.uint8),-dy,-dx,Ij.shape,0)>0; m[:18]=m[-18:]=False; m[:,:18]=m[:,-18:]=False; m=K.whole(m,900)
            if m.sum()<1800: continue
            want=dil(m,OUT+3)&full; core=dil(m,2); T=np.where((Ij&want)[None],X,0).astype(f4); got=Ij&want; src=[f'ink {j}',f'outline {a}.{u}']; ps={pc[j],pc[a]}; n=1
            while (core&~got).sum()>.03*core.sum() and n<4:
                left=core&~got; cb=cover_by(D,left,[b for b in D.who if pc[b] not in ps and D.z['par'][b]*D.z['par'][j]>-.02],E,r,.35 if n==1 else .2)
                if not cb: break
                _,cc,b,v,dy2,dx2=cb[int(r.integers(min(3,len(cb))))]; A,ok,I2=frame(D,j,b,v,dy2,dx2,ff,lv,E,m.shape); g2=I2&want
                if (g2&~got).sum()<60: break
                T,got=sew(T,got,A,g2,ff); ps.add(pc[b]); src.append(f'{b}.{v}'); n+=1
            m=K.whole(m&(cv2.morphologyEx((got).astype(np.uint8),cv2.MORPH_CLOSE,EL(2))>0),900)
            if m.sum()<1800 or (m&~got).sum()>.03*m.sum(): continue
            if kind=='new':
                cb=cover_by(D,m,[b for b in D.who if pc[b] not in ps and D.z['par'][b]*D.z['par'][j]>-.02],E,r,.3); T2=np.zeros_like(T); g2=np.zeros_like(got); n2=0; p2=set()
                while (dil(m,2)&~g2).sum()>.03*m.sum() and n2<5:
                    cb=cover_by(D,dil(m,2)&~g2,[b for b in D.who if pc[b] not in ps|p2 and D.z['par'][b]*D.z['par'][j]>-.02],E,r,.15)
                    if not cb: break
                    _,cc,b,v,dy2,dx2=cb[int(r.integers(min(2,len(cb))))]; A,ok,I2=frame(D,j,b,v,dy2,dx2,ff,lv,E,m.shape); gn=I2&want
                    if (gn&~g2).sum()<60: break
                    if n2==0: T2=np.where(gn[None],A,0).astype(f4); g2=gn
                    else: T2,g2=sew(T2,g2,A,gn,ff)
                    p2.add(pc[b]); src.append(f'+{b}.{v}'); n2+=1
                m=K.whole(m&(cv2.morphologyEx(g2.astype(np.uint8),cv2.MORPH_CLOSE,EL(2))>0),900)
                if m.sum()<1500: continue
                c1=got&g2; be=float(np.sqrt(1-AL*AL)); l1,l2=M5.at(ff,M5.levels(np.where(c1[None],T,0),ff,m&c1)),M5.at(ff,M5.levels(np.where(c1[None],T2,0),ff,m&c1)); T=np.where(c1[None],AL**2*l1+be**2*l2+AL*(T-l1)+be*(T2-l2),0).astype(f4); got=c1
            done=(T,got,m,src,n); break
        if done is None: continue
        T,got,m,src,n=done; near=dil(m,8); i=L.host(g,q,used,r); P0,ff,ok=M5.prep2(g,i,j,D); t=0
        while (P0 is None or not (ok|~near).all()) and t<8: i=L.host(g,q,used,r,best=20); P0,ff,ok=M5.prep2(g,i,j,D); t+=1
        if P0 is None or not (ok|~near).all(): continue
        w,_=L.edge(T,got&dil(m,OUT+3),P0,m,ff); i2=L.host(g,q,used,r,best=8,skip=(int(g['tile'][i]),)); P1,_,ok1=M5.prep2(g,i2,j,D); P1=P0 if P1 is None else P1; tw,_=L.edge(P1,dil(m,OUT+3)&ok1,P0,m,ff); hole=lambda V:np.where(ok[None],L.u8(V),0); H=L.place(g,i)[0]
        for k,V in (('real',X),('ours',hole(w)),('twin',hole(tw)),('none',H)): O[k].append(V[:16,16:144,16:144].astype(np.uint8))
        M.append(m[16:144,16:144]); M0.append(m0[16:144,16:144]); I.append((j,int(i),int(i2))); SRC.append(' | '.join(src)+f' | place {i}'); N.append(n)
    np.savez(f'{B}{tag}_{part}.npz',mask=np.stack(M),mask0=np.stack(M0),info=np.array(I),sources=np.array(SRC),piece=pc[[a[0] for a in I]],place=D.z['place'][[a[0] for a in I]],**{k:np.stack(v) for k,v in O.items()}); print(tag,part,len(M),'of',len(who),'strokes; px',int(np.mean([a.sum() for a in M])),'real',int(np.mean([a.sum() for a in M0])),'pieces',round(float(np.mean(N)),1),'tiles',len(used),round(time.time()-t0),'s',flush=True)
if __name__=='__main__': a=sys.argv; make(a[2],a[3],int(a[4]),int(a[5]),int(a[6]),a[7],int(a[8]) if len(a)>8 and a[8]!='0' else None,int(a[9]) if len(a)>9 else 1)

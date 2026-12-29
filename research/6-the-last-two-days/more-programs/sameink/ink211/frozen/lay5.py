"""lay5.py : the ink isn't touched at all, the papyrus is fitted to it (depth, greys, grain AND now the roughness of its surface, which the fitting had smoothed away). New outline = another stroke's, cut to where this piece has ink.
 own = the piece with its own outline (yardstick, MOVED) | cut = new outline, ink of one piece | blend = NEW INK: ink of two pieces added with weights A and sqrt(1-A^2) round their mean at every depth, so that the pattern is neither's, but greys, grain and all that hangs together in it keep their size
 lay5.py make KIND TAG PART OF SEED PLACE [PER]      env A (weight of the first piece, .75), ROUGH (1 = give the roughness back)"""
import sys,os,time; sys.path[:0]=['LABS/sameink/ink211']; import lay3 as L,numpy as np,cv2; K,G,HO,S,f4,B,EL,DS=L.K,L.G,L.HO,L.S,np.float32,L.B,L.EL,L.DS; OUT=L.OUT; AL=float(os.environ.get('A',.75)); RG=float(os.environ.get('ROUGH',1))
Q=S.Q
def hp(V):
    """what is rough in the surface: its height less its own mean over some 4 px (measured as tell3.py does)"""
    V=np.clip(V,1,255); f=Q.face(V); _,g,ok=Q.planes(V,f); fz=np.where(ok,f,g).astype(f4); return fz-G(fz,4.),ok
def prep2(g,i,j,D):
    """bare place i fitted to the papyrus round piece j; both measured on the SAME px, along the same face, until greys, grain and roughness agree there"""
    X,R,f,lv,E,q=D.get(j); H,fh,ok=L.place(g,i); full=(X>0).all(0); ff=HO.full(np.where(f>1,f,0),full&(f>1),9.); fh=HO.full(np.where(ok,fh,0),ok,9.); A=L.bend(H,fh,ok,ff); b=(R==2)&full&ok
    if b.sum()<1200: return None,ff,ok
    xf=X.astype(f4); lb,Eb=L.about(K.sheet(xf,ff),b); hx,kx=hp(xf); rx=float(hx[b&kx].std()); fill=lambda A:np.where(ok[None],A,(A*b).sum((1,2),keepdims=True)/b.sum()).astype(f4); A=fill(A)
    for n in range(3):
        l0,E0=L.about(K.sheet(np.clip(A,1,255),ff),b); A=L.refit(A,ff,l0,E0,lb,Eb)
        if n<2 and RG: h,k=hp(A); ra=float(h[b&k].std()); A=S.slid(A,((float(np.clip(rx/max(ra,.05),.6,1.8))-1)*np.clip(h,-2.5,2.5)*ok).astype(f4))
    return A.astype(f4),ff,ok
def levels(V,f,m):
    """mean grey by depth of the px m along face f"""
    P=K.sheet(V,f); return (P*m).sum((1,2))/max(1,m.sum())
def at(f,l): z=np.arange(17,dtype=f4)[:,None,None]; return np.interp(np.clip(f[None]-z,DS[0],DS[-1]),DS,l).astype(f4)
def make(kind,tag,part,of,seed,place,per=None):
    t0=time.time(); z=np.load(B+'GROUND3.npz'); g={k:z[k] for k in z.files}; D=L.Donors(place); r=np.random.default_rng([seed,part]); O={k:[] for k in ('real','ours','twin','none')}; M=[];M0=[];I=[];SRC=[]; used={}; pc=D.z['piece']; er=lambda R:cv2.erode((R==1).astype(np.uint8),np.ones((3,3),np.uint8))>0; OL={int(a):L.outline(np.asarray(D.R[a])) for a in D.who}
    for j in D.who[part::of][:per]:
        j=int(j); X,R,f,lv,E,q=D.get(j); m0=OL[j]
        if m0.sum()<700: continue
        full=(X>0).all(0); Ij=er(R)&full
        if kind=='own': cand=[(m0,'own')]
        else:
            sc=[]
            for a in D.who:
                a=int(a)
                if pc[a]==pc[j] or OL[a].sum()<900: continue
                for u in range(4): c,dy,dx=K.cover(K.turn(OL[a],u),Ij); sc.append((c*OL[a].sum(),a,u,dy,dx))          # K.cover: outline px (y,x) lies on ink px (y+dy,x+dx)
            sc=sorted(sc,key=lambda a:-a[0])[:8]; cand=[]
            for k in r.permutation(len(sc)):
                _,a,u,dy,dx=sc[k]; m=K.put(K.turn(OL[a],u).astype(np.uint8),-dy,-dx,Ij.shape,0)>0; m1=K.whole(m&Ij,500); m1=cv2.morphologyEx(m1.astype(np.uint8),cv2.MORPH_CLOSE,EL(3))>0; m1[:18]=m1[-18:]=False; m1[:,:18]=m1[:,-18:]=False
                if m1.sum()>=700: cand.append((m1,f'{a}.{u}'))
        if not cand: continue
        m,ol=cand[0]; T=X.astype(f4); kn=full; src=f'ink {j} | outline {ol}'
        if kind=='blend':
            hit=None; oth=[int(b) for b in D.who if pc[b]!=pc[j] and D.z['par'][b]*D.z['par'][j]>-.02]; sc=[]
            for b in oth:
                for v in range(4): c,dy,dx=K.cover(m,K.turn(er(np.asarray(D.R[b])),v)); sc.append((c-.10*float(np.abs(D.get(b)[4]-E).mean()),c,b,v,dy,dx))
            ff=HO.full(np.where(f>1,f,0),full&(f>1),9.)
            for _,c,b,v,dy,dx in sorted(sc,key=lambda a:-a[0])[:5]:
                Xb,Rb,fb,lb,Eb,_q=D.get(b); P=lambda A:K.put(K.turn(A,v),dy,dx,m.shape,0); XX=P(Xb).astype(f4); fp=P(fb); ok=(XX>0).all(0)&(fp>1); I2=P(er(Rb))&ok; m1=K.whole(m&I2,500); m1=cv2.morphologyEx(m1.astype(np.uint8),cv2.MORPH_CLOSE,EL(3))>0
                if m1.sum()<700: continue
                fp=HO.full(np.where(ok,fp,0),ok,5.); A=S.slid(np.where(ok[None],XX,XX.mean((1,2),keepdims=True)),(ff-fp).astype(f4)); A=L.refit(A,ff,lb,Eb,lv,E); c1=cv2.dilate(m1.astype(np.uint8),EL(OUT+3))>0; c1&=ok&full; l1,l2=at(ff,levels(T,ff,m1&c1)),at(ff,levels(A,ff,m1&c1)); be=float(np.sqrt(1-AL*AL)); T=np.where(c1[None],AL**2*l1+be**2*l2+AL*(T-l1)+be*(A-l2),T); kn=c1; m=m1; hit=b; src+=f' | second {b}.{v}'; break
            if hit is None: continue
        i=L.host(g,q,used,r); near=cv2.dilate(m.astype(np.uint8),EL(8))>0; P0,ff,ok=prep2(g,i,j,D); n=0
        while (P0 is None or not (ok|~near).all()) and n<6: i=L.host(g,q,used,r,best=20); P0,ff,ok=prep2(g,i,j,D); n+=1
        if P0 is None or not (ok|~near).all(): continue
        w,_=L.edge(T,kn&(cv2.dilate(m.astype(np.uint8),EL(OUT+3))>0),P0,m,ff)
        i2=L.host(g,q,used,r,best=8,skip=(int(g['tile'][i]),)); P1,_,ok1=prep2(g,i2,j,D); P1=P0 if P1 is None else P1; tw,_=L.edge(P1,(cv2.dilate(m.astype(np.uint8),EL(OUT+3))>0)&ok1,P0,m,ff); hole=lambda V:np.where(ok[None],L.u8(V),0); H=L.place(g,i)[0]
        for k,V in (('real',X),('ours',hole(w)),('twin',hole(tw)),('none',H)): O[k].append(V[:16,16:144,16:144].astype(np.uint8))
        M.append(m[16:144,16:144]); M0.append(m0[16:144,16:144]); I.append((j,int(i),int(i2))); SRC.append(src+f' | place {i}')
    np.savez(f'{B}{tag}_{part}.npz',mask=np.stack(M),mask0=np.stack(M0),info=np.array(I),sources=np.array(SRC),piece=pc[[a[0] for a in I]],place=D.z['place'][[a[0] for a in I]],**{k:np.stack(v) for k,v in O.items()}); print(tag,part,len(M),'of',len(D.who[part::of][:per]),'strokes; px',int(np.mean([a.sum() for a in M])),'tiles',len(used),round(time.time()-t0),'s',flush=True)
if __name__=='__main__': a=sys.argv; make(a[2],a[3],int(a[4]),int(a[5]),int(a[6]),a[7] if a[7]!='all' else None,int(a[8]) if len(a)>8 else None)

"""lay4.py : the other way round. The bare place of 0211 stays UNTOUCHED (every bending and fitting of it made its surface too smooth, .92 against 1.33 at home); the ink is laid into the one place of all that already is like its home: same greys by depth, grain, fibre run, tilt and depth of the sheet.
So the ink moves by whole layers only, its columns stay voxel for voxel the scan's own, but for the difference of greys by depth between the two papyri. New outline = another stroke's outline cut to where this piece has ink. MIX: fine pattern of one piece, coarse of another.
 lay4.py make KIND(cut|mix) TAG PART OF SEED PLACE [PER]"""
import sys,os,time; sys.path[:0]=['LABS/sameink/ink211']; import lay3 as L,numpy as np,cv2; K,G,HO,S,f4,B,EL,DS=L.K,L.G,L.HO,L.S,np.float32,L.B,L.EL,L.DS; GAIN=float(os.environ.get('GAIN',0)); OUT=L.OUT
def ground():
    z=np.load(B+'GROUND3.npz'); g={k:z[k] for k in z.files}; b=lambda a:cv2.boxFilter(a.astype(f4),-1,(112,112),borderType=cv2.BORDER_REFLECT); T=[]
    for f,ok in zip(g['f'],g['ok']): F=HO.full(np.where(ok,f,0),ok&(f>1),5.); gy,gx=np.gradient(F); T.append((b(F),b(gy),b(gx),F))
    c=(g['tile'],g['y']+80,g['x']+80); g['z0'],g['sy'],g['sx']=(np.stack([t[k] for t in T])[c] for k in range(3)); g['F']=np.stack([t[3] for t in T]); return g
def tilt(f,ok): F=HO.full(np.where(ok,f,0),ok&(f>1),5.); gy,gx=np.gradient(F); s=np.s_[24:136,24:136]; return float(F[s].mean()),float(gy[s].mean()),float(gx[s].mean()),F
def seek(g,D,j,used,r,best=5,skip=(),also=None):
    """places like the home of piece j -> position, flip of the ink, whole layers to move"""
    X,R,f,lv,E,q=D.get(j); z0,sy,sx,F=tilt(f,(X>0).all(0)); w=np.r_[np.full(4,1/7.),np.full(16,.5/.3),1/.12,1/.12]; d0=(((g['q']-q)*w)**2).sum(1)+4.*np.array([used.get(int(t),0) for t in g['tile']]); d0=np.where(np.isin(g['tile'],list(skip)),1e9,d0); n=np.rint(g['z0']-z0); fr=(g['z0']-z0-n)/.25; o=[]
    for t in range(4): a=-1. if t&1 else 1.; b=-1. if t&2 else 1.; o.append(d0+fr**2+((g['sy']-a*sy)*45/.4)**2+((g['sx']-b*sx)*45/.4)**2+np.where(np.abs(n)>1,50.,0.))
    o=np.stack(o); pick=[]; seen=set()
    for k in np.argsort(o,None):
        t,i=divmod(int(k),o.shape[1]); 
        if int(g['tile'][i]) in seen: continue
        seen.add(int(g['tile'][i])); pick.append((i,t,int(n[i]),float(o[t,i])))
        if len(pick)>=best: break
    p=pick[int(r.integers(len(pick)))]; used[int(g['tile'][p[0]])]=used.get(int(g['tile'][p[0]]),0)+1; return p
def ink(D,j,t,n,dy,dx,H,fH,lvH,EH):
    """piece j, flipped, moved in the plane and by n whole layers, greys by depth brought from its own bare papyrus to the place's -> stack, known, sure ink"""
    X,R,f,lv,E,q=D.get(j); tr=lambda A:K.put(K.turn(A,t),dy,dx,fH.shape,0); V=tr(X).astype(f4); z=np.arange(17); T=np.where((((z-n)>=0)&((z-n)<17))[:,None,None],V[np.clip(z-n,0,16)],H.astype(f4)); ok=(V>0).all(0); I=tr(cv2.erode((R==1).astype(np.uint8),np.ones((3,3),np.uint8)))>0; T=np.where(ok[None],T,H); E1=E+GAIN*(EH-E); return L.refit(T,fH,lv,E,lvH,E1) if GAIN else (T+np.interp(np.clip(fH[None]-z[:,None,None],DS[0],DS[-1]),DS,lvH-lv).astype(f4)),ok,I&ok
def make(kind,tag,part,of,seed,place,per=None):
    t0=time.time(); g=ground(); D=L.Donors(place); r=np.random.default_rng([seed,part]); O={k:[] for k in ('real','ours','twin','none')}; M=[];M0=[];I=[];SRC=[];ds=[]; used={}; pc=D.z['piece']
    for j in D.who[part::of][:per]:
        X,R,f,lv,E,q=D.get(j); m0=L.outline(R)
        if m0.sum()<700: continue
        i,t,n,d=seek(g,D,j,used,r); H,fh,ok=L.place(g,i); s=np.s_[int(g['y'][i]):int(g['y'][i])+160,int(g['x'][i]):int(g['x'][i])+160]; fH=g['F'][int(g['tile'][i])][s]; lvH,EH=L.about(K.sheet(H,fH),ok); Ij=K.turn(cv2.erode((R==1).astype(np.uint8),np.ones((3,3),np.uint8))>0,t)&K.turn((X>0).all(0),t); sc=[]
        for a in D.who:
            if pc[a]==pc[j]: continue
            m=L.outline(np.asarray(D.R[a])); 
            if m.sum()<900: continue
            for u in range(4): c,dy,dx=K.cover(K.turn(m,u),Ij); sc.append((c*m.sum()/1000.,int(a),u,dy,dx))          # the largest common shape, in 1,000 px
        sc=[a for a in sorted(sc,key=lambda a:-a[0])[:8] if a[0]>.8]; hit=None
        for k in r.permutation(len(sc)):
            c,a,u,dy,dx=sc[k]; m=K.turn(L.outline(np.asarray(D.R[a])),u); T,kn,Ik=ink(D,j,t,n,dy,dx,H,fH,lvH,EH); m1=K.whole(m&Ik,500); m1=cv2.morphologyEx(m1.astype(np.uint8),cv2.MORPH_CLOSE,EL(3))>0; m1[:18]=m1[-18:]=False; m1[:,:18]=m1[:,-18:]=False
            if m1.sum()<700 or not (ok|~(cv2.dilate(m1.astype(np.uint8),EL(8))>0)).all(): continue
            hit=(T,kn,m1,a,u); break
        if hit is None: continue
        T,kn,m,a,u=hit; src=[f'ink {j}.{t} by {n}',f'outline {a}.{u}',f'place {i}']
        if kind=='mix':
            sc=[]
            for b in D.who:
                if pc[b] in (pc[j],pc[a]) or D.z['par'][b]*D.z['par'][j]<-.02: continue
                Rb=np.asarray(D.R[b]); Ib=cv2.erode((Rb==1).astype(np.uint8),np.ones((3,3),np.uint8))>0; zb=tilt(D.z['f'][b],(np.asarray(D.V[b])>0).all(0)); nb=int(np.rint(g['z0'][i]-zb[0]))
                if abs(nb)>1: continue
                for v in range(4): c,dy,dx=K.cover(m,K.turn(Ib,v)); sc.append((c-.15*abs(g['z0'][i]-zb[0]-nb),int(b),v,nb,dy,dx))
            hit=None
            for c,b,v,nb,dy,dx in sorted(sc,key=lambda a:-a[0])[:8]:
                T2,k2,I2=ink(D,b,v,nb,dy,dx,H,fH,lvH,EH); m1=K.whole(m&I2,500); m1=cv2.morphologyEx(m1.astype(np.uint8),cv2.MORPH_CLOSE,EL(3))>0
                if m1.sum()>=700: hit=(T2,k2,m1,b,v); break
            if hit is None: continue
            T2,k2,m,b,v=hit; both=kn&k2; fill=lambda A:np.where(both[None],A,(A*both).sum((1,2),keepdims=True)/max(1,both.sum())).astype(f4); a_,_=L.bands(fill(T)); b_,lb=L.bands(fill(T2)); T=a_[0]+a_[1]+b_[2]+b_[3]+lb; kn=both; src.append(f'coarse {b}.{v}')
        P0=H.astype(f4); w,_=L.edge(T,kn&(cv2.dilate(m.astype(np.uint8),EL(OUT+3))>0),P0,m,fH); i2,t2,n2,_=seek(g,D,j,used,r,skip=(int(g['tile'][i]),)); H2,_,ok2=L.place(g,i2); s2=np.s_[int(g['y'][i2]):int(g['y'][i2])+160,int(g['x'][i2]):int(g['x'][i2])+160]; F2=g['F'][int(g['tile'][i2])][s2]; l2,E2=L.about(K.sheet(H2,F2),ok2); nn=int(np.rint(g['z0'][i]-g['z0'][i2])); z=np.arange(17); T2=np.where((((z-nn)>=0)&((z-nn)<17))[:,None,None],H2[np.clip(z-nn,0,16)],H).astype(f4)+np.interp(np.clip(fH[None]-z[:,None,None],DS[0],DS[-1]),DS,lvH-l2).astype(f4); tw,_=L.edge(np.where(ok2[None],T2,P0),(cv2.dilate(m.astype(np.uint8),EL(OUT+3))>0)&ok2,P0,m,fH); hole=lambda V:np.where((H>0),L.u8(V),0)
        for k,V in (('real',X),('ours',hole(w)),('twin',hole(tw)),('none',H)): O[k].append(V[:16,16:144,16:144].astype(np.uint8))
        M.append(m[16:144,16:144]); M0.append(m0[16:144,16:144]); I.append((int(j),int(i),int(i2),int(n))); SRC.append(' | '.join(src)); ds.append(d)
    np.savez(f'{B}{tag}_{part}.npz',mask=np.stack(M),mask0=np.stack(M0),info=np.array(I),sources=np.array(SRC),piece=pc[[a[0] for a in I]],place=D.z['place'][[a[0] for a in I]],**{k:np.stack(v) for k,v in O.items()}); print(tag,part,len(M),'of',len(D.who[part::of][:per]),'strokes; px',int(np.mean([a.sum() for a in M])),'tiles',len(used),'moved by layers',np.bincount(np.array([abs(a[3]) for a in I])).tolist(),'unlikeness',np.percentile(ds,[10,50,90]).round(1).tolist(),round(time.time()-t0),'s',flush=True)
if __name__=='__main__': a=sys.argv; make(a[2],a[3],int(a[4]),int(a[5]),int(a[6]),a[7] if a[7]!='all' else None,int(a[8]) if len(a)>8 else None)

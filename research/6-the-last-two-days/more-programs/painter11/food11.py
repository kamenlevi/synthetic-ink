"""food11.py TAG PART OF N SEED ROLLS LO HI : lessons painted from scratch (PAINTER 11). One window = a bare place of PHerc 0139 (none of the strangers' windows) of which only the coarse shape is kept; its whole fine pattern is PAINTED: bare papyrus's statistics everywhere, and in the strokes the same statistics changed by what ink does (a kind of ink by lot, a strength by lot between LO and HI, evenly in its logarithm). So ink and bare papyrus come from one hand and nothing of the making tells one from the other. The strokes stand as on a 160 px cut of a real label map, flipped, stretched by up to 15 %: the layout of writing, no ink of it. y: 1 in the strokes, 0 from 20 px outside on, 255 between. No window is made twice."""
import sys,os,time,glob; a_=sys.argv; sys.argv=['x']; sys.path[:0]=['LABS/painter11','LABS/sameink/ink211']; import paint11 as PA,numpy as np,cv2; L,K,G,S_,f4,Z0,SIG=PA.L,PA.K,PA.G,PA.S_,np.float32,PA.Z0,PA.SIG; tag,part,of,N,seed,rolls,LO,HI=a_[1],int(a_[2]),int(a_[3]),int(a_[4]),int(a_[5]),(None if a_[6]=='all' else a_[6].split(',')),float(a_[7]),float(a_[8]); O='DISK/Prizes/SAMEINK/B139T/'; OUT='DISK/Prizes/PAINTER11/'; t0=time.time(); r=np.random.default_rng([seed,part]); ST=PA.Styles(rolls); z=np.load(O+'GROUND3.npz'); V,F_,OK=z['V'],z['f'],z['ok']; lab=np.load(O+'STR/b0.npy',mmap_mode='r'); H={}; X=[];Y=[];I=[]; dt=PA.dt
def layout():
    """strokes as writing stands: a cut of a label map with 8 to 40 % ink, none of it unsure"""
    for _ in range(400):
        w=int(r.integers(len(lab))); s=float(r.uniform(.87,1.15)); n=int(round(160*s)); y,x=(int(q) for q in r.integers(0,1024-n,2)); c=np.asarray(lab[w][y:y+n,x:x+n])
        if not .08<(c==1).mean()<.40 or (c==255).mean()>.5: continue
        m=cv2.resize((c==1).astype(f4),(160,160),interpolation=cv2.INTER_AREA)>.5; m=K.turn(m.astype(np.uint8),int(r.integers(4)))>0; m=cv2.morphologyEx(m.astype(np.uint8),cv2.MORPH_OPEN,np.ones((5,5),np.uint8))>0
        if m[16:144,16:144].mean()>.07: return m,(w,y,x)
def host(h):
    if h not in H:
        X0=V[h].astype(f4); ok=OK[h]; ff=PA.HO.full(np.where(ok&(F_[h]>1),F_[h],0),ok&(F_[h]>1),9.); X0=np.where(ok[None],X0,X0[:,ok].mean(1)[:,None,None]).astype(f4); P=K.sheet(X0,ff); lv,E=L.about(P,ok); A=S_.slid(X0,(Z0-ff).astype(f4)); H[h]=(X0,ok,ff,lv,E,np.stack([G(a,SIG) for a in A]).astype(np.float16))
        if len(H)>40: H.pop(next(iter(H)))
    return H[h]
for n in range(N):
    m,at=layout(); X0,ok,ff,lv,E,Hc=host(int(r.integers(len(V)))); g=float(np.exp(r.uniform(np.log(LO),np.log(HI)))); si,sb=ST.draw_rel(r,X0,ff,ok,'0139',g,0.); Ti,Tb=PA.pattern(si,r,0),PA.pattern(sb,r,0); zz=np.arange(17,dtype=f4); prof=np.interp(Z0-zz,L.DS,si['dl']).astype(f4)[:,None,None]; lump=1+.2*G(r.normal(size=m.shape).astype(f4),9.)*9*3.5; a=PA.step((12.-PA.sd(m))/10.).astype(f4)[None]; Hc=Hc.astype(f4)
    bare=S_.slid(Hc+Tb,(ff-Z0).astype(f4)); ink=S_.slid((Hc+prof*lump[None]+Ti).astype(f4),(ff-Z0).astype(f4))
    for _ in range(2):
        l,e=L.about(K.sheet(np.clip(bare,1,255),ff),ok); bare=L.refit(bare,ff,l,e,lv,E); l,e=L.about(K.sheet(np.clip(ink,1,255),ff),m&ok if (m&ok).sum()>400 else ok); ink=L.refit(ink,ff,l,e,lv+si['dl'],E+si['dE'])
    c=lambda Q:np.stack([G(q,SIG) for q in Q]); Ic,Bc=c(ink),c(bare); W=(1-a)*Bc+a*Ic+np.cos(a*np.pi/2)*(bare-Bc)+np.sin(a*np.pi/2)*(ink-Ic); W=np.where(ok[None],np.clip(np.rint(W),1,255),0).astype(np.uint8); y=np.where(m,1,np.where(dt(~m)>=20,0,255)).astype(np.uint8); y[~ok]=255; q=np.s_[16:144,16:144]; X.append(W[:16][(slice(None),)+q]); Y.append(y[q]); I.append((*at,round(g,2),*si['who'][:2]))
    if n in (9,99) or n==N-1: print(tag,part,n+1,'windows painted',round(time.time()-t0),'s',flush=True)
np.savez(f'{OUT}food_{tag}_{part}.npz',x=np.stack(X),y=np.stack(Y),info=np.array(I,f4)); Y=np.stack(Y); print(tag,part,'DONE',len(X),'ink',round(float((Y==1).mean()),3),'bare',round(float((Y==0).mean()),3),'| kinds of ink',len(set((int(q[4]),int(q[5])) for q in I)),'strengths',[round(float(v),2) for v in np.percentile([q[3] for q in I],[5,50,95])],flush=True)

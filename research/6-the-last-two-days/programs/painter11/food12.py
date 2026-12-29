"""food12.py TAG PART OF N SEED ROLLS LO HI : lessons by PAINTER 12 (paint12 in paint11.py). One window = a real bare place of PHerc 0139 with all its fibres (hosts12.py: over 1,000 places, none on a test winding, every one equally often); over the whole window the same small share of its fine pattern is drawn anew; in the strokes everything is changed the way ink changes papyrus: a kind of ink by lot between two of 887 measured ones, a strength by lot between LO and HI (evenly in its logarithm), an edge by lot for every stroke. The strokes stand as on a 160 px cut of a real label map, flipped, stretched by up to 15 %. y: 1 in the strokes, 0 from 20 px outside on, 255 between. No window is made twice. Tag b (29 Dec, 02:05) was painted before the checker closed six of the places: pack12b.py drops its windows there; every later tag never paints on them."""
import sys,os,time,glob; a_=sys.argv; sys.argv=['x']; sys.path[:0]=['LABS/painter11/frozen12','LABS/sameink/ink211']; import paint11 as PA,numpy as np,cv2; L,K,G,S_,f4,Z0,SIG=PA.L,PA.K,PA.G,PA.S_,np.float32,PA.Z0,PA.SIG; tag,part,of,N,seed,rolls,LO,HI=a_[1],int(a_[2]),int(a_[3]),int(a_[4]),int(a_[5]),(None if a_[6]=='all' else a_[6].split(',')),float(a_[7]),float(a_[8]); O='DISK/Prizes/SAMEINK/B139T/'; OUT='DISK/Prizes/PAINTER11/'; t0=time.time(); r=np.random.default_rng([seed,part]); ST=PA.Styles(rolls); Z_=[np.load(f) for f in sorted(glob.glob(OUT+'hosts_[0-9].npz'))]; V,F_,OK,HW=(np.concatenate([q[k] for q in Z_]) for k in ('V','f','ok','win')); del Z_; order=np.random.default_rng([seed,999]).permutation(len(V)); OUT6=__import__('json').load(open('LABS/checks/work/ext2c/keep/P12_HOSTS_OUT.json'))['order_in_hosts']; order=order[~np.isin(order,OUT6)] if tag!='b' else order; assert len(V)==1060 and len(OUT6)==6; lab=np.load(O+'STR/b0.npy',mmap_mode='r'); H={}; X=[];Y=[];I=[]; dt=PA.dt
def layout():
    """strokes as writing stands: a cut of a label map with 8 to 40 % ink, none of it unsure"""
    for _ in range(400):
        w=int(r.integers(len(lab))); s=float(r.uniform(.87,1.15)); n=int(round(160*s)); y,x=(int(q) for q in r.integers(0,1024-n,2)); c=np.asarray(lab[w][y:y+n,x:x+n])
        if not .08<(c==1).mean()<.40 or (c==255).mean()>.5: continue
        m=cv2.resize((c==1).astype(f4),(160,160),interpolation=cv2.INTER_AREA)>.5; m=K.turn(m.astype(np.uint8),int(r.integers(4)))>0; m=cv2.morphologyEx(m.astype(np.uint8),cv2.MORPH_OPEN,np.ones((5,5),np.uint8))>0
        if m[16:144,16:144].mean()>.07: return m,(w,y,x)
def host(h):
    if h not in H:
        X0=V[h].astype(f4); ok=OK[h]; ff=PA.HO.full(np.where(ok&(F_[h]>1),F_[h],0),ok&(F_[h]>1),9.); X0=np.where(ok[None],X0,X0[:,ok].mean(1)[:,None,None]).astype(f4); H[h]=(X0,ok,ff)
        if len(H)>40: H.pop(next(iter(H)))
    return H[h]
for n in range(N):
    m,at=layout(); h_=int(order[(part+of*n)%len(order)]); X0,ok,ff=host(h_);          # every bare place equally often
    g=float(np.exp(r.uniform(np.log(LO),np.log(HI)))); si,sb=ST.draw_rel(r,X0,ff,ok,'0139',g,0.); W,_=PA.paint12(X0,ff,m,ok,si,sb['S'],r); W=np.where(ok[None],np.clip(np.rint(W),1,255),0).astype(np.uint8); y=np.where(m,1,np.where(dt(~m)>=20,0,255)).astype(np.uint8); y[~ok]=255; q=np.s_[16:144,16:144]; X.append(W[:16][(slice(None),)+q]); Y.append(y[q]); I.append((*at,round(g,2),*si['who'][:2],h_))
    if n in (9,99) or n==N-1: print(tag,part,n+1,'windows painted',round(time.time()-t0),'s',flush=True)
np.savez(f'{OUT}food_{tag}_{part}.npz',x=np.stack(X),y=np.stack(Y),info=np.array(I,f4)); Y=np.stack(Y); print(tag,part,'DONE',len(X),'ink',round(float((Y==1).mean()),3),'bare',round(float((Y==0).mean()),3),'| kinds of ink',len(set((int(q[4]),int(q[5])) for q in I)),'strengths',[round(float(v),2) for v in np.percentile([q[3] for q in I],[5,50,95])],flush=True)

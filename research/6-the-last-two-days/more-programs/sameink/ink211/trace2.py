"""trace2.py PART OF : PAIRED again: the same ink b of PLACE_A, at home and moved into the frame of another piece j on fitted papyrus (frame(), as every added piece is). F all steps | f1 without setting greys and grain to j's | f2 without giving the roughness back | f3 without both | S as F, and only half of it, sewn to the half of another piece. Ink px of b alone, 2 px in from its label (for S the half that is b's)."""
import os,sys; os.environ.update(OMP_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1',GROUND='PLACE_A',TWIN='0'); part,of=int(sys.argv[1]),int(sys.argv[2]); sys.argv=['x']; sys.path[:0]=['LABS/sameink/ink211']; import lay11 as M,numpy as np,cv2; L,M5,HO,dil,f4=M.L,M.M5,M.HO,M.dil,np.float32; r=np.random.default_rng([6,part]); D=L.Donors('PLACE_A'); pc=D.z['piece']
z=np.load(M.B+'GROUND_PLACE_A.npz'); g={k:z[k] for k in z.files}; g['V']=np.load(M.E0+'PLACE_A/v.npy',mmap_mode='r'); used={}; KS=('0','F','f1','f2','f3','S'); W={k:[] for k in KS}; Y=[];Y2=[];J=[]; c=np.s_[16:144,16:144]; re0,hr0=L.refit,M5.HR; same=lambda A,*a,**k:A
for b in D.who[1::2][part::of][:16]:
    b=int(b); Xb,Rb,fb=D.get(b)[:3]; mb=dil(Rb==1,2)&(Xb>0).all(0)
    if mb[c].sum()<800: continue
    for t in range(6):
        j=int(r.choice([q for q in D.who if pc[q]!=pc[b] and D.z['par'][q]*D.z['par'][b]>-.02])); X,Rj,f,lv,E,q=D.get(j); full=(X>0).all(0); ff=HO.full(np.where(f>1,f,0),full&(f>1),9.); me=dil(mb,M.W0); i=L.host(g,q,used,r,best=6); P0,_,ok=M5.prep4(g,i,j,D)
        if P0 is not None and (ok|~dil(me,6)).all(): break
    else: continue
    out={}
    for k,(a,h) in {'F':(re0,hr0),'f1':(same,hr0),'f2':(re0,0),'f3':(same,0)}.items():
        L.refit=a; M5.HR=h; A,okb,_=M.frame(D,j,b,0,0,0,ff,lv,E,mb.shape,mb); L.refit,M5.HR=re0,hr0; got=dil(me,L.OUT+3)&okb; out[k]=L.edge(np.where(got[None],A,0).astype(f4),got,P0,me,ff)[0]
        if k=='F': TF,gF=np.where(got[None],A,0).astype(f4),got
    yy,xx=np.nonzero(mb); half=np.indices(mb.shape)[int(np.ptp(xx)>np.ptp(yy))]<(np.median(xx) if np.ptp(xx)>np.ptp(yy) else np.median(yy)); g1=gF&half; cb=M.cover_by(D,mb&~half,[q for q in D.who if pc[q] not in (pc[b],pc[j])],E,r,.2)
    if not cb: continue
    _,_,b2,v2,dy2,dx2=cb[0]; A2,ok2,I2=M.frame(D,j,b2,v2,dy2,dx2,ff,lv,E,mb.shape,mb); T2,g2=M.sew(np.where(g1[None],TF,0).astype(f4),g1,A2,I2&dil(me,L.OUT+3)&dil(~half,5),ff); out['S']=L.edge(T2,g2,P0,me,ff)[0]; out['0']=Xb.astype(f4)
    for k in KS: W[k].append(np.clip(np.rint(out[k]),1,255).astype(np.uint8)[(slice(0,16),)+c])
    di=cv2.distanceTransform((Rb==1).astype(np.uint8),cv2.DIST_L2,5); Y.append((di>=2)[c]); Y2.append(((di>=2)&half&~dil(~half,8))[c]); J.append((b,j))
np.savez(f'LABS/sameink/run/trace2_{part}.npz',y=np.stack(Y),y2=np.stack(Y2),j=np.array(J),**{'w'+k:np.stack(W[k]) for k in KS}); print(part,len(Y),'pieces moved')

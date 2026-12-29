"""steps.py PART OF : the test rules point 1. The very same ink px of PLACE_A, one step done to them at a time, for readers that never learned from their line: 0 at home | J joined into fitted papyrus of its line, itself untouched | M moved into another piece's place (turned nothing, slid once) without new greys | G as M, greys and grain set to the new place's | H as G and its roughness given back | B bent. Ink px 2 px in from the label. Stores windows; steps_ask.py asks."""
import os,sys; os.environ.update(OMP_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1',TWIN='0'); part,of=int(sys.argv[1]),int(sys.argv[2]); sys.argv=['x']; sys.path[:0]=['LABS/sameink/ink211']; os.environ['GROUND']='PLACE_A'; import swap as Q,numpy as np,cv2; M,L,M5,HO,dil,f4,c=Q.M,Q.L,Q.M5,Q.HO,Q.dil,np.float32,Q.c; r=np.random.default_rng([8,part]); D=L.Donors('PLACE_A'); pl=D.z['place'].astype(str); g=Q.ground('PLACE_A'); used={}; KS='0JMGHB'; W={k:[] for k in KS}; Y=[];J=[]; re0=L.refit; same=lambda A,*a,**k:A; hr=1.5
for b in D.who[part::of]:
    b=int(b); Xb,Rb,fb,lb,Eb,qb=D.get(b); full=(Xb>0).all(0); m=Rb==1; di=cv2.distanceTransform(m.astype(np.uint8),cv2.DIST_L2,5)>=2
    if di[c].sum()<600: continue
    me=dil(m,Q.RING); got=dil(m,Q.RING+L.OUT+3)&full; ffb=HO.full(np.where(fb>1,fb,0),full&(fb>1),9.); T0=Xb.astype(f4); ok=None
    for t in range(12):
        i=L.host(g,qb,used,r,best=6+2*t); M5.HR=0; P0,_,o=M5.prep4(g,i,b,D); H,fh,okh=L.place(g,i)
        if P0 is not None and (o|~dil(me,6)).all() and (okh|~dil(me,6)).all(): ok=True; break
    if not ok: continue
    ffh=HO.full(np.where(okh&(fh>1),fh,0),okh&(fh>1),9.); l0,E0=L.about(M.K.sheet(H,ffh),okh); Hf=np.where(okh[None],H,H[:,okh].mean(1)[:,None,None]).astype(f4); out={'0':T0,'J':L.edge(np.where(got[None],T0,0).astype(f4),got,P0,me,ffb)[0],'B':L.edge(M.bent(np.where(got[None],T0,0).astype(f4),got,ffb,dil(m,2)&got,r),got,T0,me,ffb)[0]}
    for k,(a,h) in {'M':(same,0),'G':(re0,0),'H':(re0,hr)}.items(): L.refit=a; M5.HR=h; A,oa,_=M.frame(D,b,b,0,0,0,ffh,l0,E0,m.shape); L.refit=re0; ga=got&oa; out[k]=L.edge(np.where(ga[None],A,0).astype(f4),ga,Hf,me,ffh)[0]
    M5.HR=0
    for k in KS: W[k].append(np.clip(np.rint(out[k]),1,255).astype(np.uint8)[(slice(0,16),)+c])
    Y.append(di[c]); J.append(b)
np.savez(f'LABS/sameink/run/steps_{part}.npz',y=np.stack(Y),j=np.array(J),line=pl[np.array(J)],**{'w'+k:np.stack(W[k]) for k in KS}); print(part,len(Y),'pieces of ink')

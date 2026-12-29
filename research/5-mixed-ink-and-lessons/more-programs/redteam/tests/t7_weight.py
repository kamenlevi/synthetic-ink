"""T7: who carries the loss? Labels only. The loss gives all ink px of a batch one half and all blank px the other half. Real crops cut by the real cutter's rule (cutter.spot) from cell 0B's TRAINING windows (labels only); painted crops: mean label px from our own painted files (t5b: about 1 124 ink px a painted view, the same px blank in its twin)."""
import os; [os.environ.__setitem__(v,'1') for v in ('OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS')]
import sys, json, numpy as np, cv2; from scipy import ndimage as ndi
sys.path.insert(0,'LABS/fasteval/code'); import probe as Q
R2=Q.imp('train3p4r2'); cg5,px,a2,run=R2.A.frozen(); C=R2.C; cv2.setNumThreads(1); F=Q.F; r=np.random.default_rng(1)
sp=json.load(open(f'{F}/data/proxy4/grounds/full255/SPLIT3.json')); W=sorted(sp['cells']['0B']['train']); D=R2.A.Data(f'{F}/data/cgen5/pack',0,set(W)); names=[n for n in D.names]; print('training windows',len(names))
names=[names[i] for i in r.permutation(len(names))[:60]]; lab=[]; ink=[[],[],[]]
for i,n in enumerate(names):
    t,p=D.T(n),D.P(n); l=np.full(t.shape,255,np.uint8); l[px.allow_of(t,p)]=0; m=(t>=128)&p; l[m]=1; lab.append(l); L,k=ndi.label(ndi.binary_closing(t>=128,iterations=3)&m)
    fl=np.flatnonzero(L); o=np.argsort(L.ravel()[fl],kind='stable'); fl=fl[o]
    for q in np.split(fl,np.searchsorted(L.ravel()[fl],np.arange(2,k+1))):
        if len(q)>=150: ink[int(np.digitize(np.median(t.ravel()[q]),px.CUTS))].append((i,q))
print('letters by class',[len(x) for x in ink]); a=[];b=[]
while len(a)<1500:
    B=ink[int(np.searchsorted(px.CMIX,r.random(),'right'))]; i,q=B[int(r.integers(len(B)))]; c=C.spot(r,np.array(divmod(int(q[r.integers(len(q))]),px.HW)),px.TR,px.HW,lab[i],C.REACH['real'])
    if c is None: continue
    l=lab[i][c[0]:c[0]+128,c[1]:c[1]+128]; a.append((l==1).sum()); b.append((l==0).sum())
g=[]
for l in lab:
    for _ in range(40):
        y,x=r.integers(0,px.HW-127,2); q=l[y:y+128,x:x+128]
        if not (q==1).any() and (q==0).mean()>=a2.BLANKMIN: g.append((q==0).sum())
A,B,G=np.mean(a),np.mean(b),np.mean(g); P=1124.
print(f'real ink crop: {A:.0f} ink px, {B:.0f} blank px; blank crop: {G:.0f} blank px')
for nm,R,Bk,Pp in (('level 1 (U1R0, DVA1)',8,4,2),('level 4 (DVA4 and every candidate)',8,8,8),('level 8 (DVA8)',8,13,16)):
    I=R*A+Pp*P; Z=R*B+Bk*G+Pp*P; print(f'{nm}: painted views carry {Pp*P/I:.1%} of the ink half; their unpainted twins carry {Pp*P/Z:.2%} of the blank half; a painted px pushes {Z/I:.1f} x harder than the same px in its twin')

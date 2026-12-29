"""lab ink139 edge.py: the painters' fixed edge curve XS_FE / YS_FE (train3arms15.py, pinned on TR2 letters inside the labels as they lie) against 0139's own edge, labels as they lie and moved; and what the shift alone makes of a SHARP edge. Report only: the profiles had been seen before (READ_STROKES.txt)."""
import sys,io,contextlib; H='LABS/ink139'; sys.path.insert(0,H+'/code'); import numpy as np, cv2, warnings; warnings.simplefilter('ignore')
with contextlib.redirect_stdout(io.StringIO()): import read_strokes as S
XS=(-7,-5,-3,-1,1,3,5,7,11); YS=(1,.833,.769,.667,.583,.5,.389,.269,0); ED=S.ED; J=list(range(3,17)); cen=[(ED[j]+ED[j+1])/2 for j in J]; f=lambda m: ' '.join(f'{x:5.2f}' for x in m)
print('px from the edge (middle of bin)   ',' '.join(f'{c:5.1f}' for c in cen)); print('painters\' curve                    ',f(np.interp(cen,XS,YS)))
def curve(a,c,L,w):
    q=np.tensordot(w,S.P[:,a],(0,0))[c].sum(0); m=q[:,L].sum(1)/len(L)/np.maximum(q[:,17],1); m=m-q[17:19][:,L].mean(1).sum()/q[17:19,17].sum(); m[q[:,17]<300]=np.nan; deep=q[1:6][:,L].mean(1).sum()/q[1:6,17].sum()-q[17:19][:,L].mean(1).sum()/q[17:19,17].sum(); out=q[11:14][:,L].mean(1).sum()/q[11:14,17].sum()-q[17:19][:,L].mean(1).sum()/q[17:19,17].sum(); return m/deep,out/deep
for nm,c in (('all widths',[0,1,2]),('10-32 px wide',[0,1])):
    for ln,L in (('4-9',[4,5,6,7,8,9]),('8-12',[8,9,10,11,12])):
        for a in (0,1):
            m,o=curve(a,c,L,S.one); b=[curve(a,c,L,w)[1] for w in S.BW]; print(f'0139 {nm:13s} layers {ln:4s} {S.arms[a]:5s}',f(m[J]),f'| 4-10 px outside / 6-22 px inside: {o:.2f} [{np.quantile(b,.025):.2f}, {np.quantile(b,.975):.2f}]')
        d=[curve(1,c,L,w)[1]-curve(0,c,L,w)[1] for w in S.BW]; print('      moved minus lie',f'{curve(1,c,L,S.one)[1]-curve(0,c,L,S.one)[1]:+.2f} [{np.quantile(d,.025):+.2f}, {np.quantile(d,.975):+.2f}]')
print('painters\' curve, same ratio: %.2f'%(np.interp(np.arange(4.5,10),XS,YS).mean()/np.interp(np.arange(-21.5,-6),XS,YS).mean()))
g=np.random.default_rng(3); dt=lambda k: cv2.distanceTransform(k.astype(np.uint8),cv2.DIST_L2,cv2.DIST_MASK_PRECISE); sd=lambda k: dt(~k)-dt(k); sums=np.zeros((2,len(ED)-1,2))
for n in range(150):
    I=np.zeros((160,160),np.uint8); th=g.uniform(0,np.pi); d=np.array([np.cos(th),np.sin(th)])*35; cv2.line(I,tuple(int(v) for v in 80-d),tuple(int(v) for v in 80+d),1,int(g.integers(17,26))); T=I.astype(bool)
    for a,(u,l) in enumerate(((0,0),(9,9))): x=np.zeros((160,160)); x[:160-u,:160-l]=T[u:,l:]; b=np.digitize(sd(T),ED,right=True)-1; k=(b>=0)&(b<len(ED)-1); sums[a,:,0]+=np.bincount(b[k],x[k],len(ED)-1); sums[a,:,1]+=np.bincount(b[k],minlength=len(ED)-1)
m=sums[1,:,0]/np.maximum(sums[1,:,1],1); dp=sums[1,1:6,0].sum()/sums[1,1:6,1].sum(); print('SHARP strokes 17-25 px, shift only  ',f((m/dp)[J]),'| 4-10 / inside %.2f'%(sums[1,11:14,0].sum()/sums[1,11:14,1].sum()/dp)); print('the same, no shift                  ',f((sums[0,:,0]/np.maximum(sums[0,:,1],1))[J]))

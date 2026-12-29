"""thick24.py : IS THE SHEET THICKER UNDER INK, AND DOES THAT END AT THE STROKE'S BORDER? No net. In the 2.4 um scan, inked patches of 0139 (FIRST12, MORE16 and the test page's places): thickness of the sheet, height of the written face and matter in the sheet's middle, column by column, against the distance to the ink's border (px of 9.4 um), less the papyrus 25 to 60 px away in the same patch; windings drawn again."""
import sys,json,os,time; os.chdir('LABS/inkphysics'); sys.path.insert(0,'code'); import numpy as np,form3 as F,patch as P,surf as SF,mach as M,skin22 as S; from scipy import ndimage as ndi
say=F.say; f4=np.float32; B=[-99,-9,-6,-4,-2,0,2,4,6,9,13,18,25,60]; t=time.time(); PX=S.PX; by={(w[5],int(w[6])):w for w in json.load(open('out/OPEN_WINDOWS.json'))}; seen=set(); L=[]
for l in [q[:7] for n in ('FIRST12','MORE16') for q in json.load(open(f'out/{n}.json'))]+[q for i,q in enumerate(S.places()) if i not in S.OUT]:
    k=(l[0],int(l[1])+int(l[3]),int(l[2])+int(l[4]))
    if any(a==k[0] and abs(b-k[1])<120 and abs(c-k[2])<120 for a,b,c in seen) or not os.path.exists(M.pf(l)): continue
    seen.add(k); L.append(l)
R=[];ws=[]
for l in L:
    d=np.load(M.pf(l)); d={k:d[k] for k in d.files}; sh,r_,_=M.rough(d,'F2',(0,0,0))
    if r_<.8: continue
    F2=d['F2']; h,w=F2.shape[1]//2*2,F2.shape[2]//2*2; V=SF.binned(F2[:,:h,:w].astype(f4)); top,bot=SF.faces(V,68.,54.-np.asarray(sh)[0]*9.362/PX); ny,nx=top.shape
    w_=by[l[5],int(l[6])]; Y,X_=int(l[1])+int(l[3])-24,int(l[2])+int(l[4])-24          # the patch's corner in px of the segment (its canvas is 24 px wider on every side)
    lab=np.pad(np.asarray(P.label(l[5],l[6])),200,constant_values=7); y,x=Y-int(w_[3])+200,X_-int(w_[4])+200; lab=lab[y:y+176,x:x+176]; full=np.asarray(P.label(l[5],l[6])); J=np.pad(full==1,200)
    dist=np.where(J,-(ndi.distance_transform_edt(J)-.5),ndi.distance_transform_edt(~J)-.5)[y:y+176,x:x+176]; yy,xx=(np.clip(np.round(P.f2c(2*np.arange(n)+.5+d['F2at'][a],'F2')-np.asarray(sh)[a+1]-d['at'][a]).astype(int),0,175) for a,n in ((0,ny),(1,nx))); D=dist[np.ix_(yy,xx)]; ok=np.isfinite(top)&np.isfinite(bot)&(bot-top>8)&(lab[np.ix_(yy,xx)]!=7)          # 7: outside the window; the unsure px (255) round the ink count as outside the ink
    lv=SF.faces and ndi.gaussian_filter(np.where(ok,bot,np.median(bot[ok])),60/S.LP); th=(bot-top)*PX; mid=np.stack([SF.profile(V,bot,ok&(np.digitize(D,B)-1==b),np.arange(-30,1,3.),1) if (ok&(np.digitize(D,B)-1==b)).sum()>100 else np.full(11,np.nan) for b in range(len(B)-1)])
    k=np.digitize(D,B)-1; Z=np.full((len(B)-1,4),np.nan)
    for b in range(len(B)-1):
        m=ok&(k==b)
        if m.sum()>=150: Z[b]=[th[m].mean(),np.median(th[m]),((bot-lv)[m]*PX).mean(),np.nanmean(mid[b][3:9])]
    if np.isfinite(Z[-1]).all() and np.isfinite(Z[:5,0]).any(): R.append(Z-Z[-1]); ws.append(F.WD[l[0]])
R,ws=np.array(R),np.array(ws); u=np.unique(ws); r=np.random.default_rng(1); say(f'{len(R)} inked patches, {len(u)} windings  {time.time()-t:.0f}s'); say('px to the border      '+' '.join(f'{a:>4d}..{b:<3d}' if a>-90 else f' <{b:<5d} ' for a,b in zip(B[:-1],B[1:])))
for c,n in enumerate(('thickness, mean, um','thickness, median, um','written face, um outside its slow level','matter 7 to 20 um inside the face, grey')):
    m=np.nanmean(R[...,c],0); q=np.array([np.nanmean(R[np.concatenate([np.flatnonzero(ws==a) for a in r.choice(u,len(u))])][...,c],0) for _ in range(800)]); say(f'{n:42s}'+' '.join(f'{x:+7.2f} ' for x in m)); say(f'{"  error":42s}'+' '.join(f'{x:7.2f} ' for x in np.nanstd(q,0))); st=R[:,3,c]-R[:,6,c]; g=np.isfinite(st); say(f'    step across the border, 2 to 4 px each side: {st[g].mean():+.2f} +- {st[g].std(ddof=1)/g.sum()**.5:.2f} ({g.sum()} patches, over 0 in {(st[g]>0).sum()})')

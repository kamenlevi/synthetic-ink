"""Does ink lie thicker in the hollows of the face? Fine scan: mean skin grey (3-10 um below the face) against how deep the face lies below its own mean over 56 um (Gauss 6 px of the coarse scan), ink and bare; and the relief itself, robustly, by wave band."""
import sys,glob; sys.path.insert(0,'code'); import numpy as np; from scipy import ndimage as ndi
F=sorted(glob.glob('TMP')); HB=np.array([-60,-20,-10,-5,0,5,10,20,60.]); O={0:[],1:[]}; RL={0:[],1:[]}
for f in F:
    z=np.load(f); V=z['V'].astype(np.float32)/2; ok=np.isfinite(z['top'])&(z['bot']<V.shape[0]-14)&(z['top']>6)&(z['bot']-z['top']>10); lab=z['lab']; e=ndi.binary_erosion(ok,iterations=2); y,x=np.indices(ok.shape)
    for q,(face,sg) in enumerate(((z['bot'],-1),(z['top'],1))):
        g=np.where(ok,face,0); w=lambda s:ndi.gaussian_filter(g,s)/(ndi.gaussian_filter(ok*1.,s)+1e-3); h=(w(11.7)-g)*(-sg)*2.399 if True else 0          # um, + = hollow (face lies inward of its mean); 11.7 binned px = 6 coarse px
        s=np.zeros(ok.shape,np.float32)
        for d in (3,5.4,7.8,10.2): zz=np.clip(g+sg*d/2.399,0,len(V)-2); fl=zz.astype(int); s+=(V[fl,y,x]*(1-zz+fl)+V[fl+1,y,x]*(zz-fl))/4
        r=[]
        for t in (1,0):
            m=e&(lab==t); j=np.digitize(h[m],HB)-1; r.append([s[m][j==k].mean() if (j==k).sum()>100 else np.nan for k in range(len(HB)-1)]+[np.mean(h[m]>5)])
        O[q].append(r); b=[]
        for s1,s2 in ((0,1.8),(1.8,3.6),(3.6,7.2),(7.2,14.4)):
            d=(w(s1) if s1 else g)-w(s2); b.append([np.log(np.median(np.abs(d[e&(lab==t)])))for t in (1,0)])
        RL[q].append(b)
for q,nm in ((0,'WRITTEN face'),(1,'OTHER face')):
    A=np.array(O[q]); D=A[:,0]-A[:,1]; print(nm,': ink less bare skin grey by hollow depth (um, + = hollow)'); print('   ',[f'{a:.0f}..{b:.0f}' for a,b in zip(HB[:-1],HB[1:])]); print('    bare     ',np.nanmean(A[:,1,:-1],0).round(1).tolist()); print('    ink-bare ',np.nanmean(D[:,:-1],0).round(1).tolist(),'+-',(np.nanstd(D[:,:-1],0)/len(D)**.5).round(1).tolist()); sl=D[:,5:7].mean(1)-D[:,1:3].mean(1); print('    hollows (5..20) less ridges (-20..-5): %.1f +-%.1f'%(np.nanmean(sl),np.nanstd(sl)/len(sl)**.5)); R=np.array(RL[q]); d=R[:,:,0]-R[:,:,1]; print('    relief ink/bare (median size, log) waves <34, 34-68, 68-135, 135-270 um',d.mean(0).round(3).tolist(),'+-',(d.std(0)/len(d)**.5).round(3).tolist())

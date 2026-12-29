"""Does ink COVER the fibres? In the 2.4 um scan: likeness of the skin's pattern (3 to 10 um below a face) with the pattern 14-22 and 24-36 um below the same face, by wave band; ink against bare, written face and the other face as control."""
import sys,glob; sys.path.insert(0,'code'); import numpy as np; from scipy import ndimage as ndi
F=sorted(glob.glob('TMP')); BD=(('10-20 um',.45,.9),('20-40 um',.9,1.8),('40-80 um',1.8,3.6),('80-160 um',3.6,7.2)); R=[]
for f in F:
    z=np.load(f); V=z['V'].astype(np.float32)/2; ok0=np.isfinite(z['top'])&(z['bot']<V.shape[0]-14)&(z['top']>6)&(z['bot']-z['top']>17); lab=z['lab']; row=[]
    for face,sg in ((z['bot'],-1),(z['top'],1)):
        g=np.where(ok0,face,0); y,x=np.indices(ok0.shape)
        def sl(a,b):
            o=np.zeros(ok0.shape,np.float32); q=np.arange(a,b+.1,2.4)
            for d in q: zz=np.clip(g+sg*d/2.399,0,len(V)-2); fl=zz.astype(int); o+=V[fl,y,x]*(1-zz+fl)+V[fl+1,y,x]*(zz-fl)
            return o/len(q)
        S,D1,D2=sl(3,10),sl(14,22),sl(24,36); w=lambda A,s:ndi.gaussian_filter(np.where(ok0,A,0),s)/(ndi.gaussian_filter(ok0*1.,s)+1e-3); e=ndi.binary_erosion(ok0,iterations=2)
        for nm,s1,s2 in BD:
            b=[w(A,s1)-w(A,s2) for A in (S,D1,D2)]
            for t in (1,0):
                m=e&(lab==t); c=lambda i,j:float((b[i][m]*b[j][m]).mean()/np.sqrt((b[i][m]**2).mean()*(b[j][m]**2).mean())); row+=[c(0,1),c(0,2),float(np.log((b[0][m]**2).mean())),float(np.log((b[1][m]**2).mean()))]
    R.append(row)
R=np.array(R).reshape(len(F),2,4,2,4); d=R[:,:,:,0]-R[:,:,:,1]; m,s=d.mean(0),d.std(0,ddof=1)/len(F)**.5; b=R[:,:,:,1].mean(0); print(len(F),'patches')
for fi,fn in enumerate(('WRITTEN face','OTHER face')):
    print(fn)
    for k,(nm,_,_) in enumerate(BD): print(f'  {nm:10s} likeness skin / 14-22 um below: bare {b[fi,k,0]:+.2f}, ink less bare {m[fi,k,0]:+.3f} +-{s[fi,k,0]:.3f} | skin / 24-36: bare {b[fi,k,1]:+.2f}, ink less bare {m[fi,k,1]:+.3f} +-{s[fi,k,1]:.3f} | log power of the skin {m[fi,k,2]:+.3f} +-{s[fi,k,2]:.3f}, of 14-22 um {m[fi,k,3]:+.3f} +-{s[fi,k,3]:.3f}')

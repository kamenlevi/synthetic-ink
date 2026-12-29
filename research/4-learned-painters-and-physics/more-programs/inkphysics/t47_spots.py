"""t47_spots.py: HOW LARGE ARE INK'S SPOTS? Fine scan (2.4 um), 27 patches of the open half. Skin grey 3-8 um under the written face (24 um smooth; part explained by the sheet 14-22 um below taken off), less the mean of the patch's bare papyrus. Covariance of that map between two points r apart, inside the labelled strokes, less the same inside sham strokes (the label mirrored onto bare papyrus of the same patch). What ink adds to it = (variance of ink's strength) x (its shape over distance): its width is the size of the spots. Other face as control."""
import sys,glob; sys.path.insert(0,'code'); import numpy as np; from scipy import ndimage as ndi
F=sorted(glob.glob('TMP')); PX=4.798; N=768; r=np.hypot(*np.meshgrid(np.fft.fftfreq(N)*N,np.fft.fftfreq(N)*N,indexing='ij'))*PX; E=np.array([0,30,75,125,175,250,350,450,600,800]); IX=np.digitize(r.ravel(),E)-1; NB=len(E)-1
def cov(a,m):
    """sum of products and number of pairs by distance"""
    A,B=np.fft.rfft2(np.where(m,a,0),(N,N)),np.fft.rfft2(m*1.,(N,N)); c=np.fft.irfft2(np.abs(A)**2,(N,N)); n=np.fft.irfft2(np.abs(B)**2,(N,N)); k=IX<NB; return np.bincount(IX[k],c.ravel()[k],NB),np.bincount(IX[k],np.rint(n.ravel()[k]),NB)
R={q:[] for q in (0,1)}; MM={q:[] for q in (0,1)}
for f in F:
    z=np.load(f); V=z['V'].astype(np.float32)/2; ok=np.isfinite(z['top'])&(z['bot']<V.shape[0]-14)&(z['top']>6)&(z['bot']-z['top']>8); lab=z['lab']; y,x=np.indices(ok.shape)
    for q,(face,sg) in enumerate(((z['bot'],-1),(z['top'],1))):
        g=np.where(ok,face,0); w=lambda a,s:ndi.gaussian_filter(np.where(ok,a,0),s)/(ndi.gaussian_filter(ok*1.,s)+1e-3)
        def sl(um): o=0; [o:=o+(lambda zz,i:V[i,y,x]*(1-zz+i)+V[i+1,y,x]*(zz-i))(np.clip(g+sg*u/2.399,0,len(V)-1.001),np.clip(g+sg*u/2.399,0,len(V)-1.001).astype(int)) for u in um]; return o/len(um)
        a,d=w(sl((3,5.5,8)),5.),w(sl((14,18,22)),5.); good=ok&(ndi.gaussian_filter(ok*1.,5)>.6); bare=good&(lab==0); ink=good&(lab==1)
        if ink.sum()<4000 or bare.sum()<8000: continue
        b=np.cov(a[bare],d[bare]); a=a-b[0,1]/b[1,1]*(d-d[bare].mean()); sh=[]
        for fl in (lab[::-1],lab[:,::-1],lab[::-1,::-1]):
            s=bare&(fl==1); ref=bare&~s
            if s.sum()>3000 and ref.sum()>3000: sh.append((s,a[ref].mean()))
        if not sh: continue
        i_=cov(a-a[bare].mean(),ink); s_=[cov(a-m,s) for s,m in sh]; R[q].append((i_[0],i_[1],np.sum([k[0] for k in s_],0)/len(s_),np.sum([k[1] for k in s_],0)/len(s_))); MM[q].append((a[ink].mean()-a[bare].mean(),np.mean([a[s].mean()-m for s,m in sh])))
rng=np.random.default_rng(0)
for q,nm in ((0,'WRITTEN face'),(1,'OTHER face')):
    X=np.array(R[q]); M=np.array(MM[q]); n=len(X); print(nm,n,'patches; ink less bare %.2f, sham less bare %.2f'%tuple(M.mean(0)))
    def curve(ix): S=X[ix].sum(0); mu=M[ix].mean(0); return S[0]/S[1]-mu[0]**2,S[2]/S[3]-mu[1]**2
    I,B=curve(range(n)); bs=np.array([np.subtract(*curve(rng.integers(0,n,n))) for _ in range(400)]); print('   distance um  ',[f'{a}-{b}' for a,b in zip(E[:-1],E[1:])]); print('   ink          ',I.round(1).tolist()); print('   sham (bare)  ',B.round(1).tolist()); print('   what ink adds',(I-B).round(1).tolist(),'+-',bs.std(0).round(1).tolist())
    ex=I-B; c=E[:-1]/2+E[1:]/2; print('   as a share of the first',(ex/ex[0]).round(2).tolist())

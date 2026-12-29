"""How smooth is ink's skin, and over what share of a stroke? Fine scan: in small windows (24 binned px = 115 um) the size of (a) the relief of the face in waves of 34 to 135 um, (b) the skin's pattern 0-3 um outside and 3-8 um inside, as a share of the bare papyrus of the same patch; ink against bare; written and other face. If ink were an even effect the whole distribution would shift; if it is smooth spots, the low end fills up."""
import sys,glob; sys.path.insert(0,'code'); import numpy as np; from scipy import ndimage as ndi
F=sorted(glob.glob('TMP')); A={(q,k,t):[] for q in (0,1) for k in range(3) for t in (0,1)}; PP={(q,k):[] for q in (0,1) for k in range(3)}
for f in F:
    z=np.load(f); V=z['V'].astype(np.float32)/2; ok=np.isfinite(z['top'])&(z['bot']<V.shape[0]-14)&(z['top']>6)&(z['bot']-z['top']>8); lab=z['lab']; y,x=np.indices(ok.shape); I=ndi.uniform_filter((lab==1)*1.,24); B=ndi.uniform_filter((lab==0)*1.,24); O=ndi.uniform_filter(ok*1.,24)
    for q,(face,sg) in enumerate(((z['bot'],-1),(z['top'],1))):
        g=np.where(ok,face,0); w=lambda a,s:ndi.gaussian_filter(np.where(ok,a,0),s)/(ndi.gaussian_filter(ok*1.,s)+1e-3); fs=w(g,2.5)
        def sl(face_,um): o=0; [o:=o+(lambda zz,i:V[i,y,x]*(1-zz+i)+V[i+1,y,x]*(zz-i))(np.clip(face_+sg*u/2.399,0,len(V)-1.001),np.clip(face_+sg*u/2.399,0,len(V)-1.001).astype(int)) for u in um]; return o/len(um)
        for k,p in enumerate((w(g,1.8)-w(g,7.2),(lambda a:w(a,1.)-w(a,5.))(sl(fs,(-3,0))),(lambda a:w(a,1.)-w(a,5.))(sl(g,(3,5.5,8))))):
            r=np.sqrt(ndi.uniform_filter(np.where(ok,p,0)**2,24)/np.maximum(O,.3)); s=(slice(12,-12,12),)*2; r,i,b,o=r[s],I[s],B[s],O[s]; m=np.median(r[(b>.95)&(o>.9)]) if ((b>.95)&(o>.9)).sum()>20 else np.nan
            if not np.isfinite(m) or ((i>.9)&(o>.9)).sum()<8: continue
            a,c=r[(i>.9)&(o>.9)]/m,r[(b>.95)&(o>.9)]/m; A[q,k,1].append(a); A[q,k,0].append(c); PP[q,k].append(np.median(a))
E=[0,.4,.55,.7,.85,1.,1.2,1.5,2,9]; print('share of small windows by their pattern as a share of the patch own bare papyrus (each patch weighs the same)'); print(' '*52,[f'{a}-{b}' for a,b in zip(E[:-1],E[1:])])
for q,nm in ((0,'WRITTEN'),(1,'OTHER')):
    for k,kn in enumerate(('relief of the face, 34-135 um','pattern 0-3 um outside','pattern 3-8 um inside')):
        h=lambda t:np.mean([np.histogram(a,E)[0]/len(a) for a in A[q,k,t]],0); d=np.array([np.histogram(a,E)[0]/len(a)-np.histogram(c,E)[0]/len(c) for a,c in zip(A[q,k,1],A[q,k,0])]); m=np.array(PP[q,k]); print(f'{nm:8s}{kn:32s} ink ',h(1).round(2).tolist()); print(' '*41+'bare',h(0).round(2).tolist(),' ink-bare under .7: %+.3f +-%.3f; middle window of ink %.2f +-%.2f (%d patches)'%(d[:,:3].sum(1).mean(),d[:,:3].sum(1).std()/len(d)**.5,np.exp(np.log(m).mean()),m.std()/len(m)**.5,len(m)))

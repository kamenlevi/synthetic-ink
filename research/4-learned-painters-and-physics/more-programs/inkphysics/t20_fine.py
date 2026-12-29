"""Equal thickness in the FINE scan: ink less bare against depth below each face, 2.4 um steps; also how rough the face is and how even the skin is, ink against bare."""
import sys,time; sys.path.insert(0,'code'); import json,os,numpy as np,mach as M,reg as G,patch as P,surf as SF,t13_bands as T; from scipy import ndimage as ndi
S=[l for f in ('out/FIRST12.json','out/MORE16.json') for l in json.load(open(f)) if os.path.exists(M.pf(l))]; TB=[8,14,19,25,33,45]; rel=np.arange(-12,31,1.); OA=[];OB=[]; Q=[]; CA='TMP'; os.makedirs(CA,exist_ok=True)
for l in S:
    f=f'{CA}/{os.path.basename(M.pf(l))}'
    if not os.path.exists(f):
        d=np.load(M.pf(l)); sh,r,_=M.rough(d,'F2',(0,0,0)); V=SF.binned(d['F2']); o={'F2sh':np.append(sh,r)}; lab=SF.labels_at(l,o,d,'F2'); mid=54.-sh[0]*9.362/2.399; top,bot=SF.faces(V,68.,mid); np.savez(f,V=np.clip(np.rint(V*2),0,511).astype(np.uint16),lab=lab,top=top,bot=bot,sh=o['F2sh'])
    z=np.load(f); V=z['V'].astype(np.float32)/2; lab,top,bot=z['lab'],z['top'],z['bot']; ok=np.isfinite(top)&(bot<V.shape[0]-14)&(top>6); th=bot-top; a,b=ok&(lab==1),ok&(lab==0); oa=np.full((len(TB)-1,2,len(rel)),np.nan)
    for j,(x,y) in enumerate(zip(TB[:-1],TB[1:])):
        s,t=a&(th>=x)&(th<y),b&(th>=x)&(th<y)
        if min(s.sum(),t.sum())>800: oa[j,0]=SF.profile(V,bot,s,rel,-1)-SF.profile(V,bot,t,rel,-1); oa[j,1]=SF.profile(V,top,s,rel)-SF.profile(V,top,t,rel)
    OA.append(oa)
    # face roughness (um rms) in waves under 40 um and 40 to 160 um, and evenness of the skin, ink / bare, both faces
    row=[]
    for F in (bot,top):
        g=np.where(ok,F,0); w=lambda s:ndi.gaussian_filter(g,s)/(ndi.gaussian_filter(ok*1.,s)+1e-3); h1=(w(1)-w(4.2)); h2=(w(4.2)-w(17)); y,x=np.indices(ok.shape); sg=-1 if F is bot else 1; sk=np.zeros(ok.shape,np.float32)
        for q in (2,3,4): zz=np.clip(np.where(ok,F,0)+sg*q,0,len(V)-2); fl=zz.astype(int); sk+=V[fl,y,x]*(1-zz+fl)+V[fl+1,y,x]*(zz-fl)
        sk/=3; e=ndi.binary_erosion(ok,iterations=3); q=lambda A,s:float(np.sqrt(np.mean(A[s&e]**2))); sw=lambda s:ndi.gaussian_filter(np.where(ok,sk,0),s)/(ndi.gaussian_filter(ok*1.,s)+1e-3); k1,k2=sw(.6)-sw(4.2),sw(4.2)-sw(17); row+= [q(h1,a)/q(h1,b),q(h2,a)/q(h2,b),q(k1,a)/q(k1,b),q(k2,a)/q(k2,b),float(sk[a&e].mean()-sk[b&e].mean())]
    Q.append(row)
A=np.array(OA); print(len(S),'patches. INK LESS BARE at equal thickness, all thickness bins together'); st=2.399; m_=np.nanmean(A,1); 
for f,nm in ((0,'WRITTEN face'),(1,'OTHER face')): k=np.isfinite(m_[:,f,0]); m=np.nanmean(m_[:,f],0); s=np.nanstd(m_[:,f],0)/k.sum()**.5; print(nm,'\n um below ',*[f'{v*st:6.0f}' for v in rel[::2]],'\n ink-bare ',*[f'{v:6.1f}' for v in m[::2]],'\n error    ',*[f'{v:6.1f}' for v in s[::2]])
q=np.array(Q); n=len(q)**.5; nm=('face rough <40um','face rough 40-160','skin texture <40','skin texture 40-160','skin grey')
for i in range(5): print(f'{nm[i]:20s} written face ink/bare {np.median(q[:,i]):.3f} (mean {q[:,i].mean():.3f} +-{q[:,i].std()/n:.3f})   other face {np.median(q[:,5+i]):.3f} (mean {q[:,5+i].mean():.3f} +-{q[:,5+i].std()/n:.3f})')
np.savez('out/FINE.npz',A=A,rel=rel,Q=q)

"""edge.py: does the difference between ink and bare change AT THE EDGE of the stroke (ink) or slowly (place)? Coarse scan, open half: columns lined up on their own bottom (written) and top face; mean grey by depth and by signed distance to the nearest ink label (px of 9.36 um; negative = inside)."""
import sys,time; sys.path.insert(0,'code'); import json,numpy as np,patch as P,surf as SF; from scipy import ndimage as ndi
R=json.load(open('out/OPEN_WINDOWS.json')); rng=np.random.default_rng(5); C=[r for r in R if r[7]>.02]; rng.shuffle(C); C=C[:int(sys.argv[1])]; v={p:np.load(f'{P.A}/y139{p}/v.npy',mmap_mode='r') for p in 'abcd'}; y0={p:np.load(f'{P.A}/y139{p}/y0.npy',mmap_mode='r') for p in 'abcd'}
E=np.array([-99,-12,-8,-5,-3,-1.5,0,1.5,3,5,8,12,16,20,26,34,45,60,90,150]); rel=np.arange(-4,10,.5); OUT=[]; t=time.time()
for r in C:
    V=np.asarray(v[r[5]][r[6]]).astype(np.float32); b=np.asarray(P.label(r[5],r[6])); ink=b==1; bare=b==0; dist=np.where(ink,-ndi.distance_transform_edt(ink),ndi.distance_transform_edt(~ink)); use=(V.min(0)>0)
    top,bot=SF.faces(V,78.,7.5,reach=5,blur=(.5,.6,.6)); ok=use&np.isfinite(top)&(bot-top>2.5)&(bot<15.5)&(top>.5); k=np.digitize(dist,E)-1; w=np.zeros((len(E)-1,2,len(rel))); n=np.zeros(len(E)-1); th=np.zeros(len(E)-1); full=np.zeros((len(E)-1,17))
    for j in range(len(E)-1):
        s=ok&(k==j)&(ink|bare|(b==255)); n[j]=s.sum()
        if n[j]>50: w[j,0]=SF.profile(V,bot,s,rel,-1); w[j,1]=SF.profile(V,top,s,rel); th[j]=(bot-top)[s].mean(); full[j]=V[:,s].mean(1)
    OUT.append((w,n,th,full,(ink.mean(),r[0])))
W=np.array([o[0] for o in OUT]); N=np.array([o[1] for o in OUT]); T=np.array([o[2] for o in OUT]); FU=np.array([o[3] for o in OUT]); np.savez('out/EDGE.npz',W=W,N=N,T=T,FU=FU,E=E,rel=rel,seg=np.array([o[4][1] for o in OUT])); print(len(C),'windows',f'{time.time()-t:.0f}s')
ref=slice(12,17)          # 16 to 60 px from the ink = bare reference of the same window
def rep(A,nm,fmt='%6.1f'):
    B=A-np.nanmean(np.where(N[:,ref,None]>200,A[:,ref],np.nan),1,keepdims=True); B=np.where(N[:,:,None]>200,B,np.nan); m=np.nanmean(B,0); s=np.nanstd(B,0)/np.sqrt(np.isfinite(B).sum(0)); return m,s
for q,nm in ((0,'BOTTOM (written) face'),(1,'TOP face')):
    m,s=rep(W[:,:,q],nm); print(nm,'grey less that of bare papyrus 16 to 60 px away, by depth below the face (px) down the side'); print('distance to the ink edge',*[f'{(a+b)/2 if a>-50 else -14:6.1f}' for a,b in zip(E[:-1],E[1:])]); [print(f'{rel[i]:5.1f} px deep            ',*[f'{v:6.1f}' for v in m[:,i]]) for i in range(4,24,2)]; print('error at 1 px deep       ',*[f'{v:6.1f}' for v in s[:,10]])
m,s=rep(T[:,:,None],''); print('thickness (px)           ',*[f'{v:6.2f}' for v in m[:,0]]); print('error                    ',*[f'{v:6.2f}' for v in s[:,0]])

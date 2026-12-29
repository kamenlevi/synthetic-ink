import sys; sys.path.insert(0,'code'); import json,numpy as np,mach as M,reg as G,patch as P,t13_bands as T,surf as SF,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; from scipy import ndimage as ndi
S=json.load(open('out/FIRST12.json')); n=len(S); fig,ax=plt.subplots(n//2,6,figsize=(24,4.1*(n//2)))
for i,l in enumerate(S):
    d=np.load(M.pf(l)); o=T.load(l); k='F2'; V=SF.binned(d[k]); lab=SF.labels_at(l,o,d,k); mid=P.PX[k][2]-o[k+'sh'][0]*9.362/G.STEP[k]; top,bot=SF.faces(V,68.,mid); ok=np.isfinite(top)&(bot-top>8); b=np.where(ok,bot,0)
    def at(depths,face=b,sg=-1): 
        a=np.zeros(b.shape,np.float32); y,x=np.indices(b.shape)
        for q in depths: z=np.clip(face+sg*q/G.STEP[k],0,len(V)-2); f=z.astype(int); w=z-f; a+=V[f,y,x]*(1-w)+V[f+1,y,x]*w
        return a/len(depths)
    s=at((3,5.5,8)); q=at((18,22,26)); A=ax[i//2,3*(i%2)]; A.imshow(np.where(ok,s,0),cmap='gray',vmin=60,vmax=150); A.set_title(f'{i} {l[0]} 3-8 um below written face',fontsize=8); B=ax[i//2,3*(i%2)+1]; B.imshow(np.where(ok,q,0),cmap='gray',vmin=60,vmax=150); B.set_title('18-26 um below',fontsize=8)
    D=ax[i//2,3*(i%2)+2]; e=ndi.gaussian_filter(np.where(ok,s,0),6)/np.maximum(ndi.gaussian_filter(ok*1.,6),.05); D.imshow(e,cmap='gray',vmin=95,vmax=130); D.contour(lab==1,[.5],colors='r',linewidths=1); D.contour(lab==0,[.5],colors='c',linewidths=.6); D.set_title('3-8 um, blurred 30 um; red = label ink',fontsize=8)
for a in ax.ravel(): a.axis('off')
plt.tight_layout(); plt.savefig('out/view5.png',dpi=50)

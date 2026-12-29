import sys,json; sys.path.insert(0,'code'); import numpy as np,patch as P,ink,fast,glob,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; from scipy import ndimage as ndi
W=json.load(open('out/OPEN_WINDOWS.json')); v={p:np.load(f'{P.A}/y139{p}/v.npy',mmap_mode='r') for p in 'abcd'}; par=fast.tup(json.load(open('out/INK_0139.json')))
def skin(V,k):
    f=ink.face(V.astype(np.float32)); ok=np.isfinite(f); f=np.where(ok,f,ndi.gaussian_filter(np.where(ok,f,0),3)/(ndi.gaussian_filter(ok*1.,3)+1e-3)); z=np.clip(f-k,0,15.999); i=z.astype(int); y,x=np.indices(ok.shape); return V[i,y,x]*(1-z+i)+V[i+1,y,x]*(z-i)
z=[np.load(f,allow_pickle=True) for f in sorted(glob.glob('big/TRANS/*.npz'))][:2]; R=[tuple(q['at'][0]) for q in z]; M=[np.load(f) for f in sorted(glob.glob('big/WINNER/made_*.npz'))][1:3]; fig,ax=plt.subplots(4,6,figsize=(24,16))
for r,(i,y,x) in enumerate(R):
    V=np.asarray(v[W[i][5]][W[i][6]][:,max(y-60,0):y+220,max(x-60,0):x+220]); b=np.asarray(P.label(W[i][5],W[i][6]))[max(y-60,0):y+220,max(x-60,0):x+220]
    for c,k in enumerate((-1,0,1,2,4)): ax[r,c].imshow(skin(V.astype(np.float32),k),cmap='gray',vmin=30 if k<0 else 60,vmax=120 if k<0 else 170); ax[r,c].contour(b==1,[.5],colors='r',linewidths=.8); ax[r,c].set_title(f'REAL ink, {k} px below the face')
    s=skin(V.astype(np.float32),1); ax[r,5].imshow(ndi.gaussian_filter(s,3),cmap='gray',vmin=95,vmax=135); ax[r,5].contour(b==1,[.5],colors='r',linewidths=.8); ax[r,5].set_title('1 px below, blurred 3 px')
for r,q in enumerate(M):
    i,y,x=q['at']; V=np.asarray(v[W[i][5]][W[i][6]]); m=np.unpackbits(np.load(f'big/L_a/{i}.npz')['m'])[:1<<20].reshape(1024,1024).astype(bool); a=np.s_[max(y-60,0):y+220,max(x-60,0):x+220]; Q=ink.paint(V[(slice(None),)+a],m[a],dict(par,mass=30.),seed=1)
    for c,k in enumerate((-1,0,1,2,4)): ax[r+2,c].imshow(skin(Q.astype(np.float32),k),cmap='gray',vmin=30 if k<0 else 60,vmax=120 if k<0 else 170); ax[r+2,c].contour(m[a],[.5],colors='c',linewidths=.8); ax[r+2,c].set_title(f'CALCULATED (mass 30), {k} px below')
    ax[r+2,5].imshow(ndi.gaussian_filter(skin(Q.astype(np.float32),1),3),cmap='gray',vmin=95,vmax=135); ax[r+2,5].contour(m[a],[.5],colors='c',linewidths=.8)
for a in ax.ravel(): a.axis('off')
plt.tight_layout(); plt.savefig('out/view6.png',dpi=48)

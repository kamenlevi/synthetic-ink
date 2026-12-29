"""align.py: the coarse stack seen from the written face. Column by column the layers are counted from the face (lightly smoothed, 1.5 px), so that ink always lies in the same channels: 12 depths from 3 px outside to 10 px inside, and the relief of the face as a 13th picture. For picture nets that shall read ink and not learn first where the sheet lies.
 align.py windows SET      big/CARD/<SET>.npy -> big/CARD/<SET>A.npy
 align.py lesson NAME ..   big/N/<NAME>_x.npy -> big/N/<NAME>A_x.npy (same _y)"""
import sys,os,time; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,ink; from scipy import ndimage as ndi
H='LABS/inkphysics'; U=(-3,-2,-1,0,1,2,3,4,5,6,8,10)
def aligned(V):
    V=V.astype(np.float32); f=ink.face(V); ok=np.isfinite(f); g=lambda a,s:ndi.gaussian_filter(np.where(ok,a,0),s)/(ndi.gaussian_filter(ok*1.,s)+1e-3); near=ndi.gaussian_filter(ok*1.,4)>.05; f1=np.where(near,g(f,1.5),10.); f8=np.where(near,g(f,10.),10.); y,x=np.indices(f.shape); o=np.empty((13,)+f.shape,np.uint8)
    for i,u in enumerate(U): z=np.clip(f1-u,0,V.shape[0]-1.001); k=z.astype(int); o[i]=np.clip(np.rint(V[k,y,x]*(1-z+k)+V[k+1,y,x]*(z-k)),0,255)
    o[12]=np.clip(np.rint(80+20*np.where(ok,f-f8,0)),0,255); return o
if __name__=='__main__':
    t=time.time()
    if sys.argv[1]=='windows':
        for s in sys.argv[2:]:
            a=np.load(f'{H}/big/CARD/{s}.npy',mmap_mode='r'); f=f'{H}/big/CARD/{s}A.npy'
            if os.path.exists(f): continue
            o=np.lib.format.open_memmap(f+'.part','w+',np.uint8,(len(a),13)+a.shape[2:])
            for i in range(len(a)): o[i]=aligned(np.asarray(a[i]))
            o.flush(); os.replace(f+'.part',f); print(s,o.shape,f'{time.time()-t:.0f}s',flush=True)
    else:
        for n in sys.argv[2:]:
            a=np.load(f'{H}/big/N/{n}_x.npy',mmap_mode='r'); f=f'{H}/big/N/{n}A_x.npy'
            if os.path.exists(f): continue
            o=np.lib.format.open_memmap(f+'.part','w+',np.uint8,(len(a),13,128,128))
            for i in range(len(a)): o[i]=aligned(np.asarray(a[i]))
            o.flush(); os.replace(f+'.part',f); z=np.load(f'{H}/big/N/{n}_y.npz'); np.savez(f'{H}/big/N/{n}A_y.npz',**{k:z[k] for k in z.files}); print(n,o.shape,f'{time.time()-t:.0f}s',flush=True)

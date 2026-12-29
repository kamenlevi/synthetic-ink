"""p4s_once.py: geometry only (public meshes; no scan, no label): which cells of Paris 4's eight surfaces may count. Every piece of papyrus once (LAYOUT's KEEP.npz: a cell is dropped if an earlier surface lies within 60 voxels = .144 mm, with 8 cells round it), and none within 60 voxels of a shut window, of its own surface or of ANOTHER one, with 8 cells round it. -> big/P4S/JUDGE.npz"""
import sys,glob,json,time; sys.dont_write_bytecode=True; sys.path.insert(0,'LABS/layout'); import numpy as np,tifffile,io4; from scipy.spatial import cKDTree; from scipy import ndimage as ndi
H='LABS/inkphysics'; shut=json.load(open('LABS/layout/LIST_5c5.json'))['shut']; K=np.load('DISK/Prizes/LAYOUT/KEEP.npz'); t=time.time(); G={};S=[];N={}
for s in io4.SEGS:
    n=np.load(f'DISK/Prizes/LAYOUT/F_{s}.npz')['n']; ny,nx=n.shape; d=glob.glob(f'DISK/paris4_places/meshes/{s}/mesh/*.tifxyz')[0]; A=[tifffile.imread(f'{d}/{c}.tif') for c in 'xyz']; i=np.minimum(((np.arange(ny)+.5)*3.2).astype(int),A[0].shape[0]-1); j=np.minimum(((np.arange(nx)+.5)*3.2).astype(int),A[0].shape[1]-1); X=np.stack([a[np.ix_(i,j)] for a in A],-1).astype(np.float32); sh=np.zeros(n.shape,bool)
    for w,(q,y0,x0) in shut.items():
        if q==s: sh[y0//16:(y0+1024)//16,x0//16:(x0+1024)//16]=True
    fin=(X>0).all(-1); G[s]=(X,fin); N[s]=n; S.append(X[sh&fin])
T=cKDTree(np.concatenate(S)); out={}
for s in io4.SEGS:
    X,fin=G[s]; o=(N[s]>.5)&fin; near=np.zeros(o.shape,bool); yy,xx=np.nonzero(o); near[yy,xx]=np.isfinite(T.query(X[yy,xx],distance_upper_bound=60.)[0]); near=ndi.binary_dilation(near,iterations=8); assert K[s].shape==o.shape,(K[s].shape,o.shape); out[s]=K[s]&fin&~near; print(s,f'open cells {int((N[s]>.9).sum())}, may count {int((out[s]&(N[s]>.9)).sum())}, dropped as doubled {int((o&~K[s]).sum())}, near shut papyrus {int((o&near).sum())}',f'{time.time()-t:.0f}s',flush=True)
np.savez(f'{H}/big/P4S/JUDGE.npz',**out)

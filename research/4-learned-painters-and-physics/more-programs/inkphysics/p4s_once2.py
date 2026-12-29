"""p4s_once2.py : p4s_once.py MENDED (26 Dec 2026, after the checker's finding of 03:48 and 04:01). Geometry only (public meshes; no scan value beyond 'is there anything', no label): which cells of Paris 4's eight surfaces may ever be judged or teach. Three things changed: (1) BOTH closed sets count as shut: LAYOUT's some unread windows (layout/LIST_5c5.json) and SET A, the some windows closed since 21 Dec (LIST_9df.json); (2) their corners and sides are px of the 9.362 um grid and are brought to these cells' 9.6 um grid by H2/H and W2/W of p4build/RESAMPLE_<surface>.json, rounded outward; (3) blank cells (n = 0, never read) are no longer marked open. As before: every piece of papyrus once (KEEP.npz), none within 60 voxels (.144 mm) of a shut window's papyrus, of its own surface or another one, with 8 cells round it. -> big/P4S/JUDGE2.npz; JUDGE.npz stays closed."""
import sys,glob,json,time; sys.dont_write_bytecode=True; sys.path.insert(0,'LABS/layout'); import numpy as np,tifffile,io4; from scipy.spatial import cKDTree; from scipy import ndimage as ndi
H='LABS/inkphysics'; t=time.time(); F={}
for f in glob.glob('LABS/p4build/RESAMPLE_2*.json'): z=json.load(open(f)); F[f.split('_')[-1][:-5]]=(z['H2']/z['H'],z['W2']/z['W'])
band=json.load(open('LABS/layout/LIST_5c5.json'))['shut']; seta=json.load(open('LABS/checks/work/ext2c/LIST_9df.json')); SH=[(v[0],v[1],v[2]) for v in band.values()]+[(q.split('_')[1],int(q.split('_')[2])*1152,int(q.split('_')[3])*1152) for q in seta]; assert len(band)==54 and len(seta)==75 and len(set(SH))==129
K=np.load('DISK/Prizes/LAYOUT/KEEP.npz'); G={};S=[];N={};OWN={}
for s in io4.SEGS:
    n=np.load(f'DISK/Prizes/LAYOUT/F_{s}.npz')['n']; ny,nx=n.shape; d=glob.glob(f'DISK/paris4_places/meshes/{s}/mesh/*.tifxyz')[0]; A=[tifffile.imread(f'{d}/{c}.tif') for c in 'xyz']; i=np.minimum(((np.arange(ny)+.5)*3.2).astype(int),A[0].shape[0]-1); j=np.minimum(((np.arange(nx)+.5)*3.2).astype(int),A[0].shape[1]-1); X=np.stack([a[np.ix_(i,j)] for a in A],-1).astype(np.float32); sh=np.zeros(n.shape,bool); fy,fx=F[s]
    for q,y0,x0 in SH:
        if q==s: sh[int(np.floor(y0*fy/16)):int(np.ceil((y0+1024)*fy/16)),int(np.floor(x0*fx/16)):int(np.ceil((x0+1024)*fx/16))]=True
    fin=(X>0).all(-1); G[s]=(X,fin); N[s]=n; OWN[s]=sh; S.append(X[sh&fin])
T=cKDTree(np.concatenate(S)); out={}; old=np.load(f'{H}/big/P4S/JUDGE.npz'); tot=np.zeros(4,int)
for s in io4.SEGS:
    X,fin=G[s]; o=(N[s]>.5)&fin; near=np.zeros(o.shape,bool); yy,xx=np.nonzero(o); near[yy,xx]=np.isfinite(T.query(X[yy,xx],distance_upper_bound=60.)[0]); near|=OWN[s]; near=ndi.binary_dilation(near,iterations=8); full=N[s]>.9; out[s]=K[s]&fin&~near&(N[s]>0); a=(int(full.sum()),int((out[s]&full).sum()),int((old[s]&full).sum()),int((OWN[s]&out[s]).sum())); tot+=a; print(s,f'whole cells {a[0]}, may count {a[1]} (JUDGE.npz said {a[2]}), of them in a closed window {a[3]}',f'{time.time()-t:.0f}s',flush=True)
np.savez(f'{H}/big/P4S/JUDGE2.npz',**out); print('all surfaces: whole',tot[0],'may count',tot[1],'before',tot[2],'in closed windows',tot[3])
E=json.load(open(f'{H}/out/LIST_5d7.json'))
for k,v in E.items():
    q=[]; 
    for r in v:
        if r[2]>=.5: continue
        m=out[r[0]][r[3]//16:(r[3]+128+15)//16,r[4]//16:(r[4]+128+15)//16]; q.append(float(m.mean()))
    q=np.array(q); print(f'{k}: {len(q)} crops; wholly on cells that may count {int((q>.999).sum())}, half or more {int((q>=.5).sum())}, none {int((q==0).sum())}')

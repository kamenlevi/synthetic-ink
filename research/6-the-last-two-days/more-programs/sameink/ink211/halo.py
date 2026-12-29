"""halo.py TAG .. : the net's answer by distance from the stroke's edge (minus = inside): is real ink wider than its label?  and how the px beside real strokes are labelled at home"""
import sys,glob; sys.path[:0]=["LABS/sameink/ink211"]; import lay3 as L,numpy as np,cv2; D=L.Donors('PLACE_A'); O='LABS/sameink/run/b211-'; bins=[-40,-15,-8,-4,0,4,8,12,16,20,26,34,50]; print(' '*14,*(f'{b:>6d}' for b in bins[1:]))
sd=lambda m:np.where(m,-cv2.distanceTransform(m.astype(np.uint8),cv2.DIST_L2,5),cv2.distanceTransform((~m).astype(np.uint8),cv2.DIST_L2,5))
for t in sys.argv[1:]:
    Z=[np.load(f) for f in sorted(glob.glob(f'{L.B}{t}_[0-9].npz'))]; m=np.concatenate([z['mask'] for z in Z]); m0=np.concatenate([z['mask0'] for z in Z]); I=np.concatenate([z['info'] for z in Z])[:,0]; n=len(m); y=np.load(f'{O}{t}_out.npy').reshape(4,n,96,96); s=np.s_[16:112,16:112]
    for k,j,M in (('real',0,m0),('ours',1,m),('twin',2,m)): d=np.stack([sd(a)[s] for a in M]); print(f'{t:6s}{k:8s}',*(f'{y[j][(d>a)&(d<=b)].mean():6.2f}' for a,b in zip(bins[:-1],bins[1:])))
d=np.stack([sd(cv2.dilate((np.asarray(D.R[i])==1).astype(np.uint8),L.EL(2))>0) for i in D.who]); E='LABS/checks/work/runon/child/PLACE_A/b0.npy'; b=np.load(E,mmap_mode='r'); lab=np.stack([np.asarray(b[int(w.split('|')[1])][int(w.split('|')[2]):int(w.split('|')[2])+160,int(w.split('|')[3]):int(w.split('|')[3])+160]) for w in D.z['win'][D.who]])
for v,nm in ((1,'label ink'),(0,'label bare'),(255,'label unknown')): print(f'{nm:14s}',*(f'{(lab[(d>a)&(d<=q)]==v).mean():6.2f}' for a,q in zip(bins[:-1],bins[1:])))

import sys; sys.path.insert(0,'LABS/match/code'); from base import *; import read_clear as R,glob
H='LABS/ink139'; R.PX='C'; Z=R.load('S'); M=np.load(H+'/big/META.npz'); I=M['i']; F=np.load(f'{C2.OUT}/FM_clearS.npz')
P=[np.load(f) for f in sorted(glob.glob(H+'/out/L_*.npz'))]; o=np.argsort(np.concatenate([p['idx'] for p in P])); m=np.concatenate([p['mean'] for p in P])[o]
print('places equal',(Z['place'][I].astype(str)==M['place'].astype(str)).mean(),(F['place'][I].astype(str)==M['place'].astype(str)).mean(),'sd equal',(F['sd'][I]==M['sd']).all(),'bad',(F['bad'][I]!=M['bad']).sum((1,2))[:9])
for n,a,b in (('letter',0,0),('near',4,1),('far1',5,2),('far2',6,3)): d=abs(m[:,a,0]-Z['mean'][I][:,b,0]).max(1); print(n,'max diff',d.max().round(3),'patches off by >.02:',(d>.02).sum(),np.flatnonzero(d>.02)[:20],d[d>.02][:8].round(2))
A=np.load(f'{C2.OUT}/F_clearS.npy',mmap_mode='r'); X=np.load(H+'/big/X_LIE.npy',mmap_mode='r'); N=np.load(H+'/big/X_bare.npy',mmap_mode='r'); print('px equal letter',sum((np.array(A[I[n],0])==X[n]).all() for n in range(213)),'bare',sum((np.array(A[I[n],1:4])==N[n]).all() for n in range(213)),'of 213')

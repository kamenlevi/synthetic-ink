"""lab ink139 smoke.py: does lab match's unchanged inkquilt.py (f840cb49) paint with BANK_0139d_32, do its guards hold, and how bright is what it lays? Hosts: 24 of side B's plain bare spots (mk139's own test hosts), no reader."""
import sys; sys.path.insert(0,'LABS/match/code'); from base import *; import inkquilt as Q,hashlib,resource; H='LABS/'; m=lambda f: hashlib.md5(open(f,'rb').read()).hexdigest(); assert m(Q.__file__)=='f840cb4969504c439b18b035940b6742'
S=Side('B'); J=np.random.default_rng([900056,66]).permutation(S.n)[60:84]
f,name=((H+'ink139/BANK_0139d_32.npz','new') if sys.argv[1]=='new' else (H+'match/BANK_0139_32.npz','old')); md=m(f); o=[]; bad=0
for i in J:
    B=S.x(i)[1]; K=S.sd[i]<=0; w=(S.sd[i]<6)*1.; a,b=Q.paint(B,K,w,8,1.,int(i),f,md),Q.bare(B,K,w,8,1.,int(i),f,md); bad+=int((a[:,w==0]!=0).any() or (a[B==0]!=0).any() or not np.isfinite(a).all()); k=core(S.sd[i]); o.append((a-b)[:,k].mean(1))
o=np.array(o); print(name,md,'hosts',len(o),'guards broken',bad,'| ink minus twin by layer',o.mean(0).round(1),'| 4-9: %.2f'%o[:,4:10].mean(),'| peak GB',round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e9,2))

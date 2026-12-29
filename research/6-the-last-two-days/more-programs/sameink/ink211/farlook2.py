"""farlook2.py : does the finer search for papyrus bring the fitted place nearer to the home papyrus? (gap to home in spreads of the home, old search and new)"""
import sys; sys.path[:0]=["LABS/sameink/ink211"]; import lay3n as L,lay5 as M5,numpy as np,cv2; f4=np.float32; EL=L.EL; D=L.Donors('PLACE_A'); z=np.load(L.B+'GROUND3.npz'); g={k:z[k] for k in z.files}; g['q4']=np.load(L.B+'GROUND4.npz')['q4']; A=[]; js=[]; r=np.random.default_rng(5)
for p in sorted(set(D.z['piece'][D.who])): c=[int(a) for a in D.who if D.z['piece'][a]==p]; js+=[int(a) for a in r.permutation(c)[:2]]
u1,u2={},{}
for j in js:
    X,R,f,lv,E,q=D.get(j); full=(X>0).all(0); m=M5.around(R,full); q4=L.kinds_of(X,f,m); row=[q4]
    for u,k in ((u1,None),(u2,q4)):
        i=L.host(g,q,u,np.random.default_rng(j),q4=k); P,ff,ok=M5.prep4(g,i,j,D)
        if P is None: break
        row.append(L.kinds_of(np.clip(P,1,255),ff,m&ok))
    if len(row)==3: A.append(row)
A=np.array(A); s=A[:,0].std(0); n=[f'{b} {k}' for b in ('above','face','deep') for k in ('fine peaks','mid lean','mid peaks','fine run','mid run','fine 2 layers','mid 2 layers')]; print(len(A),'places | mean gap to home in spreads: old search, new search | mean distance, old and new')
for k,t in enumerate(n): print(f'{t:20s} {((A[:,1,k]-A[:,0,k]).mean()/s[k]):+.2f} {((A[:,2,k]-A[:,0,k]).mean()/s[k]):+.2f} | {np.abs(A[:,1,k]-A[:,0,k]).mean()/s[k]:.2f} {np.abs(A[:,2,k]-A[:,0,k]).mean()/s[k]:.2f}')

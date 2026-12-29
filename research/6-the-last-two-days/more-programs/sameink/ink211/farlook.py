"""farlook.py : what is still different between the fitted place and the home papyrus, 15 px and more from the ink (measured layer by layer; same window, same px)"""
import sys; sys.path[:0]=["LABS/sameink/ink211"]; import lay3 as L,lay5 as M5,numpy as np,cv2; G,EL,f4=L.G,L.EL,np.float32; D=L.Donors('PLACE_A'); z=np.load(L.B+'GROUND3.npz'); g={k:z[k] for k in z.files}; r=np.random.default_rng(5); used={}; A=[]
def look(V,m):
    F=np.stack([a-G(a,1.5) for a in V]); H=np.stack([G(a,1.5)-G(a,5.) for a in V]); o=[]
    c=lambda a,b:float((a*b)[m].mean()/np.sqrt((a*a)[m].mean()*(b*b)[m].mean()+1e-6)); gy=lambda a:np.diff(a,axis=0,append=a[-1:]); gx=lambda a:np.diff(a,axis=1,append=a[:,-1:]); k4=lambda a:float((a[m]**4).mean()/(a[m]**2).mean()**2); sk=lambda a:float((a[m]**3).mean()/(a[m]**2).mean()**1.5)
    for q in ((2,5),(6,9),(10,13)): z_=range(*q); o+=[np.mean([c(F[i],F[i+1]) for i in z_]),np.mean([c(F[i],F[i+2]) for i in z_]),np.mean([c(H[i],H[i+1]) for i in z_]),np.mean([c(H[i],H[i+2]) for i in z_]),np.mean([k4(F[i]) for i in z_]),np.mean([k4(H[i]) for i in z_]),np.mean([sk(H[i]) for i in z_]),np.mean([np.log((gx(F[i])**2)[m].mean()/(gy(F[i])**2)[m].mean()) for i in z_]),np.mean([np.log((gx(H[i])**2)[m].mean()/(gy(H[i])**2)[m].mean()) for i in z_])]
    return o
for p in sorted(set(D.z['piece'][D.who])):
    js=[int(a) for a in D.who if D.z['piece'][a]==p]; j=js[int(r.integers(len(js)))]; X,R,f,lv,E,q=D.get(j); full=(X>0).all(0); i=L.host(g,q,used,r); P4,ff,ok=M5.prep4(g,i,j,D)
    if P4 is None: continue
    H,fh,_=L.place(g,i); fh=L.HO.full(np.where(ok,fh,0),ok,9.); B=L.bend(H,fh,ok,ff); m=cv2.erode((full&ok&~(cv2.dilate((R==1).astype(np.uint8),EL(14))>0)).astype(np.uint8),EL(3))>0
    if m.sum()<1500: continue
    A.append([look(v.astype(f4),m) for v in (X,H,B,P4)])
A=np.array(A); s=A.std(0)[0]; N=[f'{b} {n}' for b in ('deep','face','above') for n in ('fine next layer','fine 2 layers','mid next layer','mid 2 layers','fine peaks','mid peaks','mid skew','fine run','mid run')]; print(len(A),'pieces;             home  place  bent  fitted | gap fitted-home in spreads')
for k,n in enumerate(N): print(f'{n:22s}',*(f'{v:6.2f}' for v in A[:,:,k].mean(0)),f'| {(A[:,3,k]-A[:,0,k]).mean()/(A[:,0,k].std()+1e-6):+.2f}')

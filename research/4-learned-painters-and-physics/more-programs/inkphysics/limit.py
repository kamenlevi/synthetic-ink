"""limit.py: BONUS. How well could the best reader tell inked from bare papyrus at 9.36 um? Papyrus + noise taken as a random texture with the measured mean and covariance over depth (seen from the written face) and waves; ink = the calculated film. Best reader of a Gaussian texture: d'^2 = mean part + pattern part, added over a stroke's area. Strength 1, 1/2, 1/4 of 0139's ink.
Unbiased: the change of the pattern comes from two halves of the windows and is multiplied crosswise."""
import sys,json,time; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,patch as P,ink,fast; from scipy import ndimage as ndi
DP=np.arange(-3,7); T=48; E=np.array([.5/T,.03,.05,.08,.12,.17,.23,.31,.4,.5]); f=np.fft.fftfreq(T); FR=np.hypot(f[:,None],f[None]); RI=[(FR>=a)&(FR<b) for a,b in zip(E[:-1],E[1:])]; w=np.hanning(T+2)[1:-1]; w2=np.outer(w,w); w2/=np.sqrt((w2**2).mean())
def stack(V,fc):
    ok=np.isfinite(fc); fs=ndi.gaussian_filter(np.where(ok,fc,0),2)/(ndi.gaussian_filter(ok*1.,2)+1e-3); y,x=np.indices(ok.shape); o=[]
    for k in DP: z=np.clip(fs-k,0,len(V)-1.001); i=z.astype(int); o.append(V[i,y,x]*(1-z+i)+V[i+1,y,x]*(z-i))
    return np.stack(o),ok
def spec(A,tiles):
    S=np.zeros((len(RI),len(DP),len(DP))); m=[]
    for y,x in tiles: q=A[:,y:y+T,x:x+T]; m.append(q.mean((1,2))); F=np.fft.fft2((q-q.mean((1,2),keepdims=True))*w2)/T; [S.__setitem__(j,S[j]+(F[:,r]@F[:,r].conj().T).real/r.sum()) for j,r in enumerate(RI)]
    return S/len(tiles),np.array(m)
if __name__=='__main__':
    nw=int(sys.argv[1]); idx,W=fast.pick(nw); par=json.load(open(f'{P.H}/out/INK_0139.json')); par['edge']=0.; v={p:np.load(f'{P.A}/y139{p}/v.npy',mmap_mode='r') for p in 'abcd'}; ST=(1.,.5,.25); O=[]; t=time.time()
    for i in idx:
        r=W[i]; V=np.asarray(v[r[5]][r[6]]).astype(np.float32); b=np.asarray(P.label(r[5],r[6])); B=(b==0)&(V.min(0)>0); f0=ink.face(V); A,ok=stack(V,f0); g=(B&ok)*1.; cs=np.pad(g.cumsum(0).cumsum(1),((1,0),(1,0))); tl=[(y,x) for y in range(0,1024-T+1,24) for x in range(0,1024-T+1,24) if (cs[y+T,x+T]-cs[y,x+T]-cs[y+T,x]+cs[y,x])/T/T>.93]
        if len(tl)<20: continue
        row=[spec(A,tl)]
        for s in ST: d,_,_=ink.change(V,ndi.binary_erosion(B,iterations=2),fast.tup(dict(par,strength=s)),seed=i); A2,_=stack(np.clip(V+d,1,255),ink.face(np.clip(V+d,1,255))); row.append(spec(A2,tl))
        O.append((row,len(tl))); print(i,len(tl),f'{time.time()-t:.0f}s',flush=True)
    n=np.array([o[1] for o in O],float); S0=sum(o[0][0][0]*k for o,k in zip(O,n))/n.sum(); M0=np.concatenate([o[0][0][1]-o[0][0][1].mean(0) for o in O]); Cm=np.cov(M0.T)+1e-2*np.eye(len(DP)); iS=[np.linalg.inv(s+1e-4*np.trace(s)*np.eye(len(DP))) for s in S0]; print(len(O),'windows',int(n.sum()),'places of 48 x 48 px (.2 mm2)'); area=T*T*(9.362e-3)**2; H=[np.arange(len(O))%2==h for h in (0,1)]
    for k,s in enumerate(ST):
        mu=[sum((o[0][k+1][1]-o[0][0][1]).sum(0) for o,q in zip(O,h) if q)/sum(o[1] for o,q in zip(O,h) if q) for h in H]; dm=mu[0]@np.linalg.solve(Cm,mu[1]); D=[sum((o[0][k+1][0]-o[0][0][0])*o[1] for o,q in zip(O,h) if q)/sum(o[1] for o,q in zip(O,h) if q) for h in H]; per=[np.trace(iS[j]@D[0][j]@iS[j]@D[1][j]) for j in range(len(RI))]; md=[np.pi*(b*b-a*a)*T*T/2 for a,b in zip(E[:-1],E[1:])]; pt=np.array(per)*np.array(md); from math import erf
        auc=lambda d2:.5*(1+erf(np.sqrt(max(d2,0))/2)); d2=dm+pt.sum(); A1=area; st=dict(cell=(16*9.362e-3)**2,stroke=.42*1.7,letter=.42*6.,line=.42*6*20); print(f'strength {s}: d2 on .2 mm2: mean part {dm:.3f}, pattern part {pt.sum():.3f} by waves',pt.round(3).tolist()); print('    best reader, pairs right:',{q:round(auc(d2*a/A1),3) for q,a in st.items()},'(areas mm2',{q:round(a,2) for q,a in st.items()},')')

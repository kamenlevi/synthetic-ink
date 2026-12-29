"""Is the rest a small local warp (the roll was moved and dried five months between the scans)? Local shifts from blocks, smoothed; judged on px left out of the fit (checkerboard of 4 px cells)."""
import sys,time; sys.path.insert(0,'code'); import json,numpy as np,mach as M,os; from scipy import ndimage as ndi
S=[l for l in json.load(open('out/FIRST12.json')) if os.path.exists(M.pf(l))][:3]; t=time.time(); D=[]
for l in S:
    d=np.load(M.pf(l)); o={'l':l,'C':d['C'].astype(np.float32)[list(M.LAY)]}
    for k in ('F2','F1'): sh,r,_=M.rough(d,k,(0,0,0) if k=='F2' else (0,-8.73,-8.73)); o[k]=M.basis(d,k,sh)
    o['X']=np.concatenate([o['F2'],o['F1']]); D.append(o)
import pickle; pickle.dump(D,open('TMP','wb'))
N=[M.normal(o['X'],o['C']) for o in D]; I=M.inner
def field(R,Pm,w,sig,m):
    """local least squares R ~ u.grad(P) with Gaussian weights of width sig (px), using only px where m; -> u (3, ...), smooth"""
    g=np.gradient(ndi.gaussian_filter(Pm,.6)); s=(sig*.45,sig,sig); G=lambda a:ndi.gaussian_filter(a*m,s,mode='nearest'); A=np.empty(R.shape+(3,3),np.float32); b=np.empty(R.shape+(3,),np.float32)
    for i in range(3):
        b[...,i]=G(g[i]*R)
        for j in range(3): A[...,i,j]=G(g[i]*g[j])
    A[...,range(3),range(3)]+=w*np.mean([g[i].var() for i in range(3)]); return np.moveaxis(np.linalg.solve(A,b[...,None])[...,0],-1,0),g
for i,o in enumerate(D):
    a=M.solve([q for j,q in enumerate(N) if j!=i],1e-8); Pm=M.predict(o['X'],a); R=o['C']-Pm; g2=o['F2'][2]; mat=g2>62; far=ndi.distance_transform_edt(~mat)>2.5; deep=ndi.distance_transform_edt(mat)>1.5; z,y,x=np.indices(R.shape); chk=((z//4+y//4+x//4)%2).astype(np.float32); print(o['l'][0],'before: air %.2f papyrus %.2f'%(I(R)[I(far)].std(),I(R)[I(deep)].std()))
    for sig in (6,10,16,30):
        out=np.zeros_like(R)
        for c in (0,1): u,g=field(R,Pm,.05,sig,(chk==c).astype(np.float32)); e=sum(u[k]*g[k] for k in range(3)); out=np.where(chk==1-c,R-e,out)
        print(f'   local shifts, width {sig:2d} px: left, on px not used: air {I(out)[I(far)].std():.2f} papyrus {I(out)[I(deep)].std():.2f} | shift size z,y,x (px)',[round(float(I(u[k])[I(deep)].std()),3) for k in range(3)],'by band',(M.power(I(out)).sum(0)/M.power(I(o["C"])).sum(0)).round(3),flush=True)
print(f'{time.time()-t:.0f}s')

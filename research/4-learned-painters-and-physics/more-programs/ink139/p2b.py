"""lab ink139 p2b.py: 0500P2 training pieces, meshes only: half-cell offset of the 2.215 um labels on the 9.362 um canvas, and what the later registration (r2) adds. + = label lies down / right."""
import sys; sys.path.insert(0,'LABS/ink139/code'); from grid import *; import os
S=[s for s in json.load(open('LABS/READERWORK/ds/SPLIT.json'))['segments'] if s['split']=='TRAIN' and s['sample']=='PHerc0500P2'][:46:9]; t='PHerc0500P2/transforms/PLACE-to-PLACE-'; J_=[(t+r+'/fit/transform.json',P+f'T_P2_{r}.json') for r in ('r1','r2')]
for s in S:
    b=f"PHerc0500P2/segments/{s['long']}/mesh/{s['seg']}-on-"; os.makedirs(P+s['seg'],exist_ok=True); J_+=[(b+f'{v}.tifxyz/{a}.tif',P+f"{s['seg']}/{n}_{a}.tif") for v,n in (('PLACE-9.362um','m9'),('PLACE-2.215um','m24')) for a in 'xyz']+[(s['sv'].rstrip('/')+'/0/.zarray',P+s['seg']+'/sv9.json')]
def g(j):
    if not os.path.exists(j[1]): open(j[1],'wb').write(get(j[0]))
list(TP(12).map(g,J_)); X=aff('T_P2_r1.json')
try: Y=T2('T_P2_r2.json')
except Exception as e: Y=None; print('r2 has no spline:',repr(e)[:80]); B=aff('T_P2_r2.json'); Y=lambda x: x@B[:,:3].T+B[:,3]
print('half-cell rule: ',round(10*(1-2.215/9.362),2))
for s in S:
    s=s['seg']; M=rd(s+'/m9'); q=np.argwhere((M>0).all(-1)); q=q[np.random.default_rng(0).permutation(len(q))[:1500]]; p=inv(X,M[q[:,0],q[:,1]]); H9,W9=J(s+'/sv9.json')['shape'][1:]; m=rd(s+'/m24'); r,c,n=match(p,m,H9,W9,m.shape[0]*20,m.shape[1]*20,20,q); f=lambda v: np.nanpercentile(v,(50,5,95)).round(2).tolist(); dy,dx=r*H9/(m.shape[0]*20)-q[:,0]*20,c*W9/(m.shape[1]*20)-q[:,1]*20
    z=M.copy(); z[~(M>0).all(-1)]=np.nan; gy,gx=np.gradient(z,20.,axis=0),np.gradient(z,20.,axis=1); a,b=gy[q[:,0],q[:,1]],gx[q[:,0],q[:,1]]; nn=np.cross(a,b); nn/=np.linalg.norm(nn,axis=1,keepdims=True); F=np.stack([a,b,nn],-1); ok=np.isfinite(F).all((1,2)); x=M[q[:,0],q[:,1]]; d=np.linalg.solve(F[ok],(Y(p)-x)[ok][...,None])[...,0]
    print(s,'canvas',H9,W9,'mesh offset rows',f(dy),'cols',f(dx),'| registration rest r2 - r1: rows',f(d[:,0]),'cols',f(d[:,1]),'normal',f(d[:,2]),'| label lies: down',round(np.nanmedian(dy)-np.median(d[:,0]),1),'right',round(np.nanmedian(dx)-np.median(d[:,1]),1))

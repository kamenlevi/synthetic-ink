"""lab ink139 grid.py: do the canvases of the public renderings (1.129 / 2.399 / 9.362 um) show the same sheet point at the same relative place? For nodes of the 9.362 um mesh, find by Gauss-Newton where the finer mesh passes through the same point (old transforms r1, the ones the renderings were made with), then compare with 'same relative place' (what a resize of the label image assumes). Result in 9.362 um px: where the label's matter lies minus where the resize puts it; + = down / right... sign: ink minus label."""
import sys; sys.path.insert(0,'LABS/ink139/code'); from cause import *; import tifffile,io,os; from s3 import get; from concurrent.futures import ThreadPoolExecutor as TP
def match(p,F,H9,W9,Hf,Wf,stp,q,rows=None):
    """p: points in the fine volume of 9.362 um nodes q (row, col nodes); F: fine mesh (h, w, 3); -> canvas coordinates (row, col) in the fine canvas"""
    r=q[:,0]*20.*Hf/H9/stp; c=q[:,1]*20.*Wf/W9/stp; s=lambda A,r,c: np.stack([cv2.remap(A[...,a].astype(np.float32),c.astype(np.float32)[None],r.astype(np.float32)[None],1,borderMode=cv2.BORDER_CONSTANT,borderValue=float('nan'))[0] for a in range(3)],-1); G=F.astype(np.float32).copy(); G[(F<=-1e8).any(-1)|(F==-1).all(-1)]=np.nan
    for _ in range(12):
        x=s(G,r,c); gr=(s(G,r+1,c)-s(G,r-1,c))/2; gc=(s(G,r,c+1)-s(G,r,c-1))/2; n=np.cross(gr,gc); n/=np.linalg.norm(n,axis=1,keepdims=True); A=np.stack([gr,gc,n],-1); ok=np.isfinite(A).all((1,2))&np.isfinite(x).all(1); d=np.zeros((len(p),3)); d[ok]=np.linalg.solve(A[ok],(p[ok]-x[ok])[...,None])[...,0]; d[~ok]=np.nan; r=r+np.clip(d[:,0],-3,3); c=c+np.clip(d[:,1],-3,3)
    return r*stp,c*stp,d[:,2]
if __name__=='__main__':
    s='PLACE'; M=rd(s+'/m9'); q=np.argwhere((M>0).all(-1)); q=q[np.random.default_rng(0).permutation(len(q))[:3000]]; p=inv(A9,M[q[:,0],q[:,1]]); H9,W9=J(s+'/sv9.json')['shape'][1:]; m=rd(s+'/m24'); H,W=m.shape[0]*20,m.shape[1]*20; r,c,n=match(p,m,H9,W9,H,W,20,q); y,x=q[:,0]*20.,q[:,1]*20.; k=np.isfinite(r+c); dy,dx=r*H9/H-y,c*W9/W-x
    print('nodes',k.sum(),'normal rest (px 2.399)',np.nanpercentile(n,(5,50,95)).round(2)); print('label canvas place (as resized) minus 9.362 um place, px: rows',np.nanpercentile(dy,(5,50,95)).round(2),'cols',np.nanpercentile(dx,(5,50,95)).round(2))
    for nm,v in (('rows',dy),('cols',dx)): A=np.c_[np.ones(k.sum()),y[k]/H9,x[k]/W9]; b,*_=np.linalg.lstsq(A,v[k],rcond=None); print(nm,'= const, per height, per width',b.round(2),'rest',np.std(v[k]-A@b).round(2))
    b=r[k],y[k]; print('rows fine = a + b*rows9',np.polyfit(y[k],r[k],1).round(4),'cols',np.polyfit(x[k],c[k],1).round(4))

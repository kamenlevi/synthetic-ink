"""lab ink139 grid_all.py: grid.py for all 14 pieces of 0139 and 2 training pieces of 0814, both label scans, from three bands of rows. Per piece: label canvas place minus 9.362 um place, px (+ = label lies down / right of the matter)."""
import sys; sys.path.insert(0,'LABS/ink139/code'); from grid import *
T8=(aff('T0814_PLACE-to-PLACE-r1.json'),aff('T0814_PLACE-to-PLACE-r1.json')); O={}
def one(s,z8,m):
    X9,X1=T8 if z8 else (A9,A1); M=rd(s+'/m9'); H9,W9=J(s+'/sv9.json')['shape'][1:]; ok=(M>0).all(-1); b=[np.load(f'{P}{s}/{m}_band_{a}.npz') for a in 'xyz']; H,W=map(int,b[0]['shape']); R=b[0]['R']; out=[]
    for i,r0 in enumerate(R):
        G=np.stack([k['B'][i] for k in b],-1); u=np.argwhere(ok); fr=u[:,0]*20.*H*20/H9/20-r0; u=u[(fr>4)&(fr<17)]
        if len(u)<30: continue
        u=u[np.random.default_rng(i).permutation(len(u))[:700]]; p=inv(X9,M[u[:,0],u[:,1]]); p=inv(X1,p) if m=='m1' else p
        q=u.astype(float); r,c,n=match_band(p,G,H9,W9,H,W,r0,q); out.append(np.c_[r*H9/(H*20)-q[:,0]*20,c*W9/(W*20)-q[:,1]*20,n,q*20/[H9,W9]])
    v=np.concatenate(out); return v[np.isfinite(v).all(1)&(abs(v[:,2])<30)]
def match_band(p,G,H9,W9,H,W,r0,q):
    r=q[:,0]*20.*H/H9-r0; c=q[:,1]*20.*W/W9; G=G.astype(np.float32).copy(); G[(G==-1).all(-1)]=np.nan; s=lambda r,c: np.stack([cv2.remap(G[...,a],c.astype(np.float32)[None],r.astype(np.float32)[None],1,borderMode=cv2.BORDER_CONSTANT,borderValue=float('nan'))[0] for a in range(3)],-1).astype(np.float64)
    for _ in range(10):
        x=s(r,c); gr=(s(r+1,c)-s(r-1,c))/2; gc=(s(r,c+1)-s(r,c-1))/2; n=np.cross(gr,gc); n/=np.linalg.norm(n,axis=1,keepdims=True); A=np.stack([gr,gc,n],-1); ok=np.isfinite(A).all((1,2))&np.isfinite(x).all(1); d=np.full((len(p),3),np.nan); d[ok]=np.linalg.solve(A[ok],(p[ok]-x[ok])[...,None])[...,0]; r=r+np.clip(d[:,0],-3,3); c=c+np.clip(d[:,1],-3,3)
    return (r+r0)*20,c*20,d[:,2]
if __name__=='__main__':
    for s in list(J('PIECES.json'))+['PLACE','PLACE']:
        z8=s in ('PLACE','PLACE'); l=[]
        for m in ('m1','m24'):
            v=one(s,z8,m); f=lambda j: tuple(np.percentile(v[:,j],(50,5,95)).round(2).tolist()); A=np.c_[np.ones(len(v)),v[:,3:]]; g=[np.linalg.lstsq(A,v[:,j],rcond=None)[0][1:].round(2).tolist() for j in (0,1)]; O[f'{s}_{m}']=dict(n=len(v),dy=f(0),dx=f(1),normal=f(2),growth=g); l.append(f"{ {'m1':'1.129','m24':'2.399'}[m]} um: rows {f(0)} cols {f(1)} n {len(v)} growth {g}")
        print('0814' if z8 else '0139',s,'|',' | '.join(l),flush=True)
    json.dump(O,open('LABS/ink139/out/GRID_ALL.json','w'),indent=1)

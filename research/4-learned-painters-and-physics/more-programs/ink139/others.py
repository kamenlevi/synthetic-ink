"""lab ink139 others.py: geometry only. (1) 0343P: lab realp4's meshes (dl343, read only) + the later registration r2. (2) Paris 4: where labels drawn on the 7.91 um canvas and maps drawn on the 1.129 um canvas lie on the 2.4 um canvas our Paris 4 windows come from. + = down / right."""
import sys,json,io,numpy as np,tifffile; sys.path.insert(0,'LABS/ink139/code'); from cause import T2 as T2_, inv; from grid import match; from s3 import get,ls; import cause
class T2(T2_):
    def __init__(s,raw): cause.J=lambda f: raw; T2_.__init__(s,'x')
tr=lambda k: json.loads(get(k)); lin=lambda d: np.array(d['transformation_matrix']); f=lambda v: np.nanpercentile(v,(50,5,95)).round(2).tolist(); tif=lambda k: tifffile.imread(io.BytesIO(get(k)))
if sys.argv[1]=='0343P':
    p='PHerc0343P/transforms/PLACE-to-PLACE-'; A=lin(tr(p+'r1/fit/transform.json')); d=tr(p+'r2/fit/transform.json'); B=T2(d) if 'deformation' in d and d['deformation'] else (lambda x: x@lin(d)[:,:3].T+lin(d)[:,3]); print('r2 with spline:', isinstance(B,T2)); D='LABS/real3/dl343/'; import glob
    for g in sorted({x.split('/')[-1][:14] for x in glob.glob(D+'*_c_x.tif')}):
        M=np.stack([tifffile.imread(f'{D}{g}_c_{a}.tif') for a in 'xyz'],-1).astype(float); ok=(M>0).all(-1); m=M.copy(); m[~ok]=np.nan; gy,gx=np.gradient(m,20.,axis=0),np.gradient(m,20.,axis=1); n=np.cross(gy,gx); n/=np.linalg.norm(n,axis=-1,keepdims=True); k=np.argwhere(ok&np.isfinite(n).all(-1)); k=k[np.random.default_rng(0).permutation(len(k))[:2000]]; j=(k[:,0],k[:,1]); x=M[j]; e=(B(x)-(x@A[:,:3].T+A[:,3])); y=-np.linalg.solve(A[:,:3],e.T).T; s=np.linalg.solve(np.stack([gy[j],gx[j],n[j]],-1),y[...,None])[...,0]; h=10*(1-2.215/8.64); print(g,'rest rows',f(s[:,0]),'cols',f(s[:,1]),'normal',f(s[:,2]),'| label lies down %.1f right %.1f'%(h-np.median(s[:,0]),h-np.median(s[:,1])))
else:
    segs=[k for k,_ in ls('PHercParis4/segments/','/')][:24]; o=[]; from concurrent.futures import ThreadPoolExecutor as TP; ex=TP(12)
    for b,l_ in zip(segs,ex.map(lambda b: ls(b+'mesh/'),segs)):
        z={k:int(v) for k,v in l_ if k.endswith('/x.tif') and 'intermediate' not in k and '-t2' not in k}; g=lambda t: next(((k,v) for k,v in z.items() if t in k),None)
        if g('-7.91um') and g('-2.4um'): o.append((g('-2.4um')[1],b,g('-7.91um')[0][:-5],g('-2.4um')[0][:-5]))
    o.sort(); X=lin(tr('PHercParis4/transforms/PLACE-to-PLACE-r1/fit/transform.json'))  # 2.4 -> 7.91
    print('smallest 2.4 um meshes, MB:',[round(3*x[0]/1e6) for x in o[:6]],flush=True)
    for s,b,k7,k2 in o[:1]:
        F=list(ex.map(tif,[k+a+'.tif' for k in (k7,k2) for a in 'xyz'])); M=np.stack(F[:3],-1).astype(float); m=np.stack(F[3:],-1).astype(np.float32); H7,W7=M.shape[0]*20,M.shape[1]*20
        try: sv=[k for k,_ in ls(b+'surface-volumes/','/') if '/2.4um' in k][0]; H2,W2=json.loads(get(sv+'0/.zarray'))['shape'][1:]; src='volume'
        except Exception: H2,W2=m.shape[0]*20,m.shape[1]*20; src='mesh x 20'
        q=np.argwhere((M>0).all(-1)); q=q[np.random.default_rng(0).permutation(len(q))[:1200]]; p=inv(X,M[q[:,0],q[:,1]]); r,c,n=match(p,m,H7,W7,H2,W2,20,q); dy,dx=q[:,0]*20*H2/H7-r,q[:,1]*20*W2/W7-c; print(b.split('/')[2],'2.4 um canvas',H2,W2,'('+src+')','7.91 um canvas',H7,W7,'MB',round(3*s/1e6),'| 7.91 um labels enlarged to 2.4 um lie down',f(dy),'right',f(dx),'px of 2.4 um | normal rest',f(n),'nodes',int(np.isfinite(dy).sum())); 

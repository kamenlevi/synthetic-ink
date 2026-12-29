"""lab ink139 cause.py: where should 0139's ink lie in the public 9.362 um surface volume, given the label's place, if the OLD registration (r1, hand-picked landmarks) is off and the organisers' later one (r2, dense correlation + thin-plate spline) is right? No ink, no label values, no scan values: meshes and transforms only.
g = node of the old 9.362 um mesh (every 20 px). M9(g) = point of the 9.362 um scan shown there. p24 = the sheet point meant (trace volume 2.399 um) = r1^-1 M9. The labels were drawn on renderings of the 2.399 / 1.129 um scans at the same g. True place of the labelled matter in the 9.362 um scan: Y24 = r2(p24); Y1 = r2(24to9) r2(1to24) r1(1to24)^-1 p24. D = Y - M9, split into rows, columns (px) and along the normal (layers). + = down / right of the label."""
import sys, json, numpy as np, cv2; P='LABS/ink139/pub/'; J=lambda f: json.load(open(P+f))
def aff(f): return np.array(J(f)['transformation_matrix'])
class T2:
    def __init__(s,f): d=J(f); s.A=np.array(d['transformation_matrix']); e=d['deformation']; s.c=np.array(e['centre']); s.k=e['scale']; s.P=np.array(e['control_points']); s.w=np.array(e['weights']); s.a=np.array(e['affine']); s.L=(np.array(d['moving_landmarks']),np.array(d['fixed_landmarks'])); s.first=0; s.pn=(s.P-s.c)/s.k if abs(s.P).max()>50 else s.P; s.first=min((0,1),key=lambda q: (setattr(s,'first',q),np.linalg.norm(s(s.L[0])-s.L[1],axis=1).mean())[1])
    def lin(s,x): return x@s.A[:,:3].T+s.A[:,3]
    def __call__(s,x):
        q=(x-s.c)/s.k; o=np.concatenate([s.w.T@(-np.linalg.norm(q[i:i+20000,None]-s.pn[None],axis=2)).T for i in range(0,len(q),20000)],1).T; h=np.c_[np.ones(len(q)),q] if s.first==0 else np.c_[q,np.ones(len(q))]; return s.lin(x)+o+h@s.a
inv=lambda A,x: np.linalg.solve(A[:,:3],(x-A[:,3]).T).T
rd=lambda p: np.stack([cv2.imread(f'{P}{p}_{a}.tif',cv2.IMREAD_UNCHANGED) for a in 'xyz'],-1).astype(np.float64)
A9,A1=aff('T_24to9_r1.json'),aff('T_1to24_r1.json'); B9,B1=T2('T_24to9_r2.json'),T2('T_1to24_r2.json')
def field(seg):
    """-> dict of node maps (rows, cols, 3): D1 (1.129 um labels), D24 (2.399 um labels) in (row px, col px, normal voxels), ok"""
    M=rd(f'{seg}/m9'); ok=(M>0).all(-1); m=M.copy(); m[~ok]=np.nan; gy=np.gradient(m,20.,axis=0); gx=np.gradient(m,20.,axis=1); n=np.cross(gx,gy); n/=np.linalg.norm(n,axis=-1,keepdims=True); good=ok&np.isfinite(n).all(-1)&np.isfinite(gy).all(-1); x=M[good]; p=inv(A9,x); y24=B9(p); y1=B9(B1(inv(A1,p))); o={}
    for k,y in (('D24',y24),('D1',y1)):
        F=np.stack([gy[good],gx[good],n[good]],-1); d=np.linalg.solve(F,(y-x)[...,None])[...,0]; z=np.full(M.shape,np.nan); z[good]=d; o[k]=z
    o['stretch']=(np.nanmedian(np.linalg.norm(gy,axis=-1)),np.nanmedian(np.linalg.norm(gx,axis=-1))); o['M']=M; o['good']=good; return o
if __name__=='__main__':
    for n,b in (('24to9',B9),('1to24',B1)): e0=np.linalg.norm(b.lin(b.L[0])-b.L[1],axis=1); e=np.linalg.norm(b(b.L[0])-b.L[1],axis=1); print(n,'landmark error, straight part',e0.mean().round(3),'with spline',e.mean().round(4),'max',e.max().round(3),'(constant first)' if b.first==0 else '(constant last)')
    s='PLACE'; M=rd(s+'/m9'); m24=rd(s+'/m24'); print('m9',M.shape,'m24',m24.shape,'invalid',(M<=0).any(-1).mean().round(3)); q=np.argwhere((M>0).all(-1))[::997]; p=inv(A9,M[q[:,0],q[:,1]])
    for nm,(ry,rx) in dict(canvas=(27920/7180,37920/9740),scale=(9.362/2.399*1.,)*2,nodes=((m24.shape[0]-1)/(M.shape[0]-1),(m24.shape[1]-1)/(M.shape[1]-1))).items():
        yy,xx=q[:,0]*ry,q[:,1]*rx; k=(yy<m24.shape[0]-1)&(xx<m24.shape[1]-1); v=np.stack([cv2.remap(m24[...,a].astype(np.float32),xx[k].astype(np.float32)[None],yy[k].astype(np.float32)[None],1)[0] for a in range(3)],-1); print(' 2.399 um mesh at the same place, reading',nm,'ratio',round(ry,4),round(rx,4),': median distance',np.median(np.linalg.norm(v-p[k],axis=1)).round(2),'px of 2.399 um')
    f=lambda z: [round(float(v),2) for v in np.nanpercentile(z,(50,5,95))]
    for s in J('PIECES.json'):
        o=field(s); print(s,'px stretch',np.round(o['stretch'],3).tolist(),'| 1.129 um labels: rows',f(o['D1'][...,0]),'cols',f(o['D1'][...,1]),'normal',f(o['D1'][...,2]),'| 2.399: rows',f(o['D24'][...,0]),'cols',f(o['D24'][...,1]),'normal',f(o['D24'][...,2]))

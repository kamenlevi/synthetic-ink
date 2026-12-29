""""""
import re,json,time; src=open('LABS/inkphysics/code/cleanNN.py').read(); i=src.index("miss=sorted("); exec(src[src.index('"""',3)+3:i]); t0=time.time()
def grid(m,Y,X):
    """the middles of 64 x 64 cells -> points, known"""
    A,nn,ok=m; y=(Y+16*np.arange(64)+8)/ST; x=(X+16*np.arange(64)+8)/ST; yy,xx=np.meshgrid(y,x,indexing='ij'); inside=(yy>=0)&(xx>=0)&(yy<=A.shape[0]-1)&(xx<=A.shape[1]-1); k=(mc(ok.astype(np.float32),[yy,xx],order=1)>.99)&inside; return np.stack([mc(A[...,c],[yy,xx],order=1) for c in range(3)],-1),k
WI=json.load(open(f'{H}/out/OPEN_WINDOWS.json')); UP=json.load(open(f'{H}/out/UP_LIST.json')); L=[('open',i,w[0],float(w[3]),float(w[4])) for i,w in enumerate(WI)]+[('up',i,w[1],float(w[3]),float(w[4])) for i,w in enumerate(UP)]; O={f'{a}_{b}':np.zeros((n,64,64),bool) for a in ('struck','near') for b,n in (('open',len(WI)),('up',len(UP)))}; kn={'open':np.zeros((len(WI),64,64),bool),'up':np.zeros((len(UP),64,64),bool)}
PP=[];NN=[];ww=[]; mem={}
for sh in sorted({q[1] for q in SEAL}):
    m=mesh(sh)
    for q in SEAL:
        if q[1]==sh: p,n=pts(m,q[3],q[4],st=.4); PP.append(p); NN.append(n); ww.append(np.full(len(p),q[2]))
P=np.concatenate(PP); N=np.concatenate(NN); T=cKDTree(P); say(len(P),'points on NN sealed windows',f'{time.time()-t0:.0f}s')
for sh in sorted({q[2] for q in L}):
    m=mesh(sh)
    for a,i,s,Y,X in L:
        if s!=sh: continue
        p,k=grid(m,Y,X); kn[a][i]=k; d,j=T.query(p[k],distance_upper_bound=40); g=np.isfinite(d); h=np.full(k.sum(),99.); lat=h.copy()
        if g.any(): v=p[k][g]-P[j[g]]; h[g]=np.abs((v*N[j[g]]).sum(-1)); lat[g]=np.sqrt(np.maximum(d[g]**2-h[g]**2,0))
        z=np.zeros((64,64),bool); z[k]=(h<3)&(lat<12); O[f'struck_{a}'][i]=z; z=np.zeros((64,64),bool); z[k]=(h<24)&(lat<16); O[f'near_{a}'][i]=z
np.savez_compressed(f'{H}/out/CLEAR0139.npz',**O,known_open=kn['open'],known_up=kn['up'])
for b in ('open','up'):
    s,n,k=O[f'struck_{b}'],O[f'near_{b}'],kn[b]; f=lambda z:z.sum((1,2))/np.maximum(k.sum((1,2)),1); say(f'{b}: {len(s)} windows; cells with a mesh {int(k.sum())}; STRUCK (same papyrus as a sealed window) {s.sum()/k.sum():.4f} of them, on {int((f(s)>0).sum())} windows, over a tenth on {int((f(s)>.1).sum())}, over half on {int((f(s)>.5).sum())}; NEAR (within 24 voxels) {n.sum()/k.sum():.4f}, on {int((f(n)>0).sum())} windows, over half on {int((f(n)>.5).sum())}')
say(f'{time.time()-t0:.0f}s')

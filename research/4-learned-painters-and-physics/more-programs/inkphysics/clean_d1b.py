"""cleanup1b.py : cleanNN.py's count for the 150 windows of D1b (new139up, judged 24 Dec 06:16) against y139's open half, where every lesson came from, and the half D1 counted: did D1b judge on papyrus its lessons had seen, on neighbouring sheets? Public meshes and corner numbers only. -> out/CLEAN_D1B.json"""
import json,glob,os,time; import numpy as np,tifffile; from scipy.spatial import cKDTree; from scipy.ndimage import map_coordinates as mc
H='LABS/inkphysics'; M='DISK/LAB_SHEETS/dl0139/raw'; SC=.99609; ST=20*SC; t0=time.time(); J=lambda f:json.load(open(f'{H}/out/{f}.json')); W={os.path.basename(f).split('_')[1]:(int(os.path.basename(f).split('_')[0][1:]),f) for f in glob.glob(f'{M}/w*_x.tif')}; say=lambda *a:print(*a,flush=True)
SEAL=[(q[0],q[1],W[q[1]][0],float(q[3]),float(q[4])) for q in J('UP_LIST')]; OPEN=[(w[0],float(w[3]),float(w[4]),1) for w in J('OPEN_WINDOWS')]+[(w[2],w[3]*SC,w[4]*SC,2) for w in J('LIST_9c4')]
def mesh(sh):
    f=W[sh][1]; X=np.stack([tifffile.imread(f.replace('_x.tif',f'_{c}.tif')).astype(np.float32) for c in 'xyz'],-1); ok=(X[...,0]>0)&(X[...,2]>0); n=np.cross(np.gradient(X,axis=1),np.gradient(X,axis=0)); n/=np.linalg.norm(n,axis=-1,keepdims=True)+1e-9; return X,n,ok
def pts(m,Y,X,n=1024,st=.5):
    A,nn,ok=m; y=np.arange(max(Y/ST,0),min((Y+n)/ST,A.shape[0]-1),st); x=np.arange(max(X/ST,0),min((X+n)/ST,A.shape[1]-1),st); yy,xx=np.meshgrid(y,x,indexing='ij'); k=mc(ok.astype(np.float32),[yy,xx],order=1)>.99; g=lambda B:np.stack([mc(B[...,c],[yy,xx],order=1) for c in range(3)],-1)[k]; q,v=g(A),g(nn); return q,v/(np.linalg.norm(v,axis=-1,keepdims=True)+1e-9)
miss=sorted({s for s,*_ in OPEN if s not in W}); say(len(SEAL),'sealed windows;',len(OPEN),'opened ones, sheets without a mesh:',miss); S=[]; by={}
for i,q in enumerate(SEAL): by.setdefault(q[1],[]).append(i)
P=[None]*len(SEAL)
for sh,ix in by.items():
    m=mesh(sh)
    for i in ix: P[i]=pts(m,SEAL[i][3],SEAL[i][4])[0]
near={W[q[1]][0] for q in SEAL}; hit=[np.zeros(len(p),np.int8) for p in P]; sheets=sorted({o[0] for o in OPEN if o[0] in W and min(abs(W[o[0]][0]-k) for k in near)<=3})
for sh in sheets:
    m=mesh(sh); w0=W[sh][0]; todo=[i for i,q in enumerate(SEAL) if abs(q[2]-w0)<=3 and len(P[i])]
    for kind in (1,2,4):
        E=[pts(m,o[1],o[2]) for o in OPEN if o[0]==sh and o[3]==kind]; E=[e for e in E if len(e[0])]
        if not E: continue
        X,N=np.concatenate([e[0] for e in E]),np.concatenate([e[1] for e in E]); t=cKDTree(X)
        for i in todo:
            d,j=t.query(P[i],distance_upper_bound=30); g=np.isfinite(d)
            if not g.any(): continue
            v=P[i][g]-X[j[g]]; h=np.abs((v*N[j[g]]).sum(-1)); lat=np.sqrt(np.maximum(d[g]**2-h**2,0)); k=np.zeros(len(P[i]),bool); k[g]=(h<3)&(lat<12); hit[i]|=(k*kind).astype(np.int8)
    say(f'sheet {sh} winding {w0}  {time.time()-t0:.0f}s')
out=[[q[0],q[1],q[2],*(round(float(((h&k)>0).mean()),3) if len(h) else 0. for k in (1,2,4,7))] for q,h in zip(SEAL,hit)]; json.dump(out,open(f'{H}/out/CLEAN_D1B.json','w')); A=np.array([o[3:] for o in out]); say('of the NN sealed windows, with this much of their papyrus on windows whose labels were opened:'); [say(f'  {n:28s} over .01: {int((A[:,c]>.01).sum())}, over .05: {int((A[:,c]>.05).sum())}, over .10: {int((A[:,c]>.10).sum())}, over .30: {int((A[:,c]>.30).sum())}; mean {A[:,c].mean():.3f}') for c,n in enumerate(('y139, open half','y139, half counted by D1','new139up, opened by D1b','any of them'))]; say('the worst:',sorted([(o[6],o[0],o[2]) for o in out],reverse=True)[:14]); cl=[o for o in out if o[6]<=.01]; say('CLEAN (at most .01):',len(cl),'windows on windings',{w:sum(o[2]==w for o in cl) for w in sorted({o[2] for o in cl})})

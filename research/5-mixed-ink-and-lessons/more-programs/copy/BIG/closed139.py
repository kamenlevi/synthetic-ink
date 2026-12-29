"""closed139.py I N | join (lab copy, 27 Dec; the test rules points 4 and 5): what of the open packs of the known rolls may teach K128, by cells of 16 px.
0139 (y139a, new139up): every cell's middle placed in the scan PLACE by the public mesh (lab badly's layered_b.mesh), then the checker's near.far(.., '0139', teaching=True): closed under rim + 24 voxels; and 160 + 12 voxels off the 24 squares by lot (STEP_0139_1) and T's eleven (their nets of points). A cell that can't be placed is closed.
0841 and 0009B: open whole by LIST_81a.
LIST_83c: one source window in ten of every pack by lot: its real strokes serve the kept windows alone (outlines and donors), so it teaches nowhere; nor does any cell of another window on the same papyrus (0139: within 40 voxels; else the same sheet's px).
-> CLOSED.npz (pack: bool [windows, 64, 64], closed to teaching), LIST_83c.json, places_PACK.npz (makelist's places that are left)"""
import sys,os,json,numpy as np; os.environ['OMP_NUM_THREADS']='1'; sys.dont_write_bytecode=True; H=os.path.dirname(os.path.abspath(__file__)); sys.path[:0]=['LABS/night/up/layered','LABS/night/up','LABS/lot/code','LABS/checks/work/ext2c/shut2']
from scipy import ndimage as ndi; from scipy.spatial import cKDTree
A='DISK/Prizes/atra9'; L='DISK/Prizes/OURREADER_W/labels'; PK=('y139a','new139up','new0841a','new0009b','new0009b2'); c=np.arange(64)*16+7.5
def names(p): return json.load(open(f'{A}/{p}/names.json'))
def squares():
    j=json.load(open('LABS/lot/right/out/STEP_0139_1.json')); f=[f'DISK/Prizes/LOT/right/nets/0139_{q}.npz' for q in j['counted']]; t=[f'DISK/Prizes/LOT/nets/T{k:02d}_their.npz' for k in range(1,16)]; t=[q for q in t if os.path.exists(q)]; X=[np.load(q)['X'].reshape(-1,3) for q in f+t]; return len(f),len(t),cKDTree(np.concatenate(X)[np.isfinite(np.concatenate(X)).all(1)])
def part(i,n):
    import layered_b as B, near; nf,nt,K=squares(); assert nf==24 and nt==11,(nf,nt); M={}; o={}
    J=[(p,w,q) for p in PK[:2] for w,q in enumerate(names(p))]; J=sorted(J,key=lambda q:q[2]['seg']); segs=sorted({q[2]['seg'] for q in J}); mine=set(segs[i::n])
    for p,w,q in J:
        s=q['seg']
        if s not in mine: continue
        P=np.full((64,64,3),np.nan)
        try:
            if s not in M: M.clear(); M[s]=B.mesh('0139',s)
            X,ok,u=M[s]; u=np.broadcast_to(u,2); I,Q=np.meshgrid(((q['y0']+c)*u[0])/20,((q['x0']+c)*u[1])/20,indexing='ij'); k=ndi.map_coordinates(ok.astype(np.float32),[I,Q],order=1,cval=0)>.999; P=np.stack([ndi.map_coordinates(np.where(ok,X[...,a],0),[I,Q],order=1) for a in range(3)],-1); P[~k]=np.nan
        except (SystemExit,FileNotFoundError,AssertionError,KeyError) as e: print('not placed',s,type(e).__name__,str(e)[:80],flush=True) if s not in o.setdefault('bad',[]) else None; o['bad'].append(s)
        g=np.isfinite(P).all(-1); C=np.ones((64,64),bool); why=np.zeros((64,64),np.uint8); why[~g]=1
        if g.any(): x=P[g]; d,_=near.far(x,'0139',teaching=True,reach=200.); e=K.query(x,distance_upper_bound=400)[0]; a=d<near.I['0139']['rim']+24; b=e<172; C[g]=a|b; v=np.zeros(len(x),np.uint8); v[b]=3; v[a]=2; why[g]=v
        o[p,w]=(C,why,P.astype(np.float32))
    ks=[k for k in o if k!='bad']; np.savez(f'{H}/closed_{i}.npz',k=np.array([(PK.index(p),w) for p,w in ks]),C=np.stack([o[k][0] for k in ks]),why=np.stack([o[k][1] for k in ks]),P=np.stack([o[k][2] for k in ks])); print('part',i,len(ks),'windows',flush=True)
def join(n):
    N={p:names(p) for p in PK}; C={p:np.zeros((len(N[p]),64,64),bool) for p in PK}; W={p:np.zeros((len(N[p]),64,64),np.uint8) for p in PK}; P={p:np.full((len(N[p]),64,64,3),np.nan,np.float32) for p in PK[:2]}; seen=0
    for i in range(n):
        z=np.load(f'{H}/closed_{i}.npz')
        for (p,w),a,b,x in zip(z['k'],z['C'],z['why'],z['P']): C[PK[p]][w]=a; W[PK[p]][w]=b; P[PK[p]][w]=x; seen+=1
    assert seen==len(N['y139a'])+len(N['new139up'])
    r=np.random.default_rng([128,9]); R={}
    for p in PK: z=np.load(f'{L}/{p}_p.npz'); w=np.unique(z['mark_window'][z['place_mark']]); w=w[[(~C[p][q]).mean()>.7 for q in w]]; R[p]=sorted(r.choice(w,max(3,round(len(N[p])/10)),False).tolist())
    x=np.concatenate([P[p][w][np.isfinite(P[p][w]).all(-1)] for p in PK[:2] for w in R[p]]); K=cKDTree(x)
    for p in PK[:2]:
        g=np.isfinite(P[p]).all(-1); d=K.query(P[p][g],distance_upper_bound=60)[0]; a=np.zeros(g.shape,bool); a[g]=d<40; W[p][a&~C[p]]=4; C[p]|=a
    f={}          # 0841, 0009B: by the sheet's own px
    for p in PK[2:]:
        for w,q in enumerate(N[p]):
            for s in PK[2:]:
                for v in R[s]:
                    e=N[s][v]
                    if e['seg']==q['seg'] and abs(e['y0']-q['y0'])<1056 and abs(e['x0']-q['x0'])<1056: yy=(q['y0']+c>e['y0']-32)&(q['y0']+c<e['y0']+1056); xx=(q['x0']+c>e['x0']-32)&(q['x0']+c<e['x0']+1056); a=yy[:,None]&xx[None]; W[p][w][a&~C[p][w]]=4; C[p][w]|=a
        for w in R[p]: assert C[p][w].all()
    np.savez_compressed(f'{H}/CLOSED.npz',**C); np.savez_compressed(f'{H}/WHY.npz',**W); json.dump(R,open(f'{H}/LIST_83c.json','w'))
    for p in PK:
        z=dict(np.load(f'{L}/{p}_p.npz')); I=np.pad(C[p].astype(np.int32).cumsum(1).cumsum(2),((0,0),(1,0),(1,0))); 
        def free(w,q): y,x=q[:,0].astype(int),q[:,1].astype(int); a,b,e,g=y//16,(y+127)//16+1,x//16,(x+127)//16+1; return I[w,b,g]-I[w,a,g]-I[w,b,e]+I[w,a,e]==0
        k=free(z['mark_window'][z['place_mark']],z['place']); n0=[len(z['place']),len(z['beside']),len(z['bare'])]; m0=len(np.unique(z['place_mark'])); z['place_mark'],z['place']=z['place_mark'][k],z['place'][k]
        for t in ('beside','bare'): k=free(z[f'{t}_window'],z[t]); z[f'{t}_window'],z[t]=z[f'{t}_window'][k],z[t][k]
        for t in ('even_ink','even_none'): z[f'{t}_window'],z[t]=z[f'{t}_window'][:0],z[t][:0]
        np.savez(f'{H}/places_{p}.npz',**z); w=W[p]; print(f'{p}: {len(N[p])} windows, reserved {len(R[p])}; of the cells not placed {np.mean(w==1):.3f}, closed by LIST_81a {np.mean(w==2):.3f}, near the squares by lot or T {np.mean(w==3):.3f}, beside reserved {np.mean(w==4):.3f} | places {n0} -> {[len(z[t]) for t in ("place","beside","bare")]}, marks {m0} -> {len(np.unique(z["place_mark"]))}')
if __name__=='__main__': join(int(sys.argv[2])) if sys.argv[1]=='join' else part(int(sys.argv[1]),int(sys.argv[2]))

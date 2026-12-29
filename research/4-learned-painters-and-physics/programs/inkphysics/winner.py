"""winner.py [n]: does a big net that learned ink from REAL letters only (the First Letters winner's, studio.py, unchanged, processor) take calculated ink for ink? Crops of 128 px of the open half: made-up strokes on bare papyrus at mass 10 (0139's recipe), 30, 60 and 'no physics' (K = 1, mass 10), their bare twins, and real ink. Log odds, inner 96 px. Stored after every crop."""
import sys,os,json,time; sys.dont_write_bytecode=True; os.environ['OMP_NUM_THREADS']='1'; sys.path[:0]=['LABS/inkphysics/code','LABS/checks/work/runon/studio']
import numpy as np,torch; torch.set_num_threads(1); import studio as SU,patch as P,ink,fast
n=int(sys.argv[1]); H=P.H; W=json.load(open(f'{H}/out/OPEN_WINDOWS.json')); v={p:np.load(f'{P.A}/y139{p}/v.npy',mmap_mode='r') for p in 'abcd'}; rng=np.random.default_rng(31); par=fast.tup(json.load(open(f'{H}/out/INK_0139.json'))); S=SU.weights('cpu',torch.float32); out=f'{H}/big/WINNER'; os.makedirs(out,exist_ok=True); t=time.time()
def ask(V,y,x):
    q=torch.from_numpy(np.ascontiguousarray(V[:16,y:y+128,x:x+128])[None]).float().clamp_(0,200).div_(255)
    with torch.inference_mode(): return SU.net(q,S)[0,16:112,16:112].numpy()
import bench as BE; LEARNED={16,17,28,29,35,39,40,41,43,44,45,46}          # windings on the maker's lists (faint/learned.py), PLACE = PLACE's papyrus
clean=lambda i:BE.wind(W[i][0]) not in LEARNED
idx=[i for i in json.load(open(f'{H}/out/SPEC2.json'))['_windows'] if clean(i)]; rng.shuffle(idx); ri=[i for i,w in enumerate(W) if w[7]>.04 and clean(i)]; rng.shuffle(ri); print(len(idx),'windows for made strokes,',len(ri),'for real ink, windings the net never learned',flush=True)
for j in range(n):
    i=idx[j%len(idx)]; r=W[i]; f=f'{out}/made_{j}.npz'
    if not os.path.exists(f):
        V=np.asarray(v[r[5]][r[6]]); m=np.unpackbits(np.load(f'{H}/big/L_a/{i}.npz')['m'])[:1<<20].reshape(1024,1024).astype(bool); b=np.asarray(P.label(r[5],r[6])); fc=ink.face(V)
        for _ in range(200):
            ys,xs=np.nonzero(m); k=rng.integers(len(ys)); y,x=int(np.clip(ys[k]-64+rng.integers(-20,21),0,896)),int(np.clip(xs[k]-64+rng.integers(-20,21),0,896)); a=np.s_[y+16:y+112,x+16:x+112]
            if 1200<m[a].sum()<6500 and (b[y:y+128,x:x+128]==1).sum()==0 and np.isfinite(fc[a][m[a]]).mean()>.8: break
        o=dict(m=m[a],b=b[a],bare=ask(V,y,x),at=[i,y,x])
        for nm,q in (('m10',{}),('m30',dict(mass=30.))): o[nm]=ask(ink.paint(V,m,dict(par,**q),seed=j),y,x)
        np.savez(f,**o)
    i=ri[j]; r=W[i]; f=f'{out}/real_{j}.npz'
    if not os.path.exists(f):
        V=np.asarray(v[r[5]][r[6]]); b=np.asarray(P.label(r[5],r[6])); ys,xs=np.nonzero(b==1)
        for _ in range(200):
            k=rng.integers(len(ys)); y,x=int(np.clip(ys[k]-64+rng.integers(-20,21),0,896)),int(np.clip(xs[k]-64+rng.integers(-20,21),0,896)); a=np.s_[y+16:y+112,x+16:x+112]
            if 1200<(b[a]==1).sum()<6500 and (b[a]==0).sum()>1200: break
        np.savez(f,b=b[a],p=ask(V,y,x),at=[i,y,x])
    print(j,f'{time.time()-t:.0f}s',flush=True)

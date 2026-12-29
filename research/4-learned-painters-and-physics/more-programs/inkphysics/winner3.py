"""winner3.py SPEC.json N: the winner's net on made strokes with the parameter sets of SPEC, same places for all, windings it never learned; stored after every crop -> big/WIN3/<name>_<j>.npz"""
import sys,os,json,time; sys.dont_write_bytecode=True; os.environ['OMP_NUM_THREADS']='1'; sys.path[:0]=['LABS/inkphysics/code','LABS/checks/work/runon/studio']
import numpy as np,torch; torch.set_num_threads(1); import studio as SU,patch as P,ink,fast,bench as BE
H=P.H; W=json.load(open(f'{H}/out/OPEN_WINDOWS.json')); v={p:np.load(f'{P.A}/y139{p}/v.npy',mmap_mode='r') for p in 'abcd'}; S=SU.weights('cpu',torch.float32); out=f'{H}/big/WIN3'; os.makedirs(out,exist_ok=True); sp=json.load(open(sys.argv[1])); base=fast.tup(json.load(open(f'{H}/out/INK_0139.json'))); L={16,17,28,29,35,39,40,41,43,44,45,46}; idx=[i for i in json.load(open(f'{H}/out/SPEC2.json'))['_windows'] if BE.wind(W[i][0]) not in L]; t=time.time()
def ask(V,y,x):
    q=torch.from_numpy(np.ascontiguousarray(V[:16,y:y+128,x:x+128]).astype(np.float32)[None]).clamp_(0,200).div_(255)
    with torch.inference_mode(): return SU.net(q,S)[0,16:112,16:112].numpy()
def plain(V,m,s):          # control: the stroke's papyrus simply blurred in the plane, all layers, no physics
    from scipy import ndimage as ndi; w=ndi.gaussian_filter(m.astype(np.float32),1.5)[None]; return np.clip(np.rint(V*(1-w)+ndi.gaussian_filter(V.astype(np.float32),(0,s,s))*w),1,255).astype(np.uint8)
for j in range(int(sys.argv[2])):
    rng=np.random.default_rng([77,j]); i=idx[rng.integers(len(idx))]; r=W[i]; V=np.asarray(v[r[5]][r[6]]); b=np.asarray(P.label(r[5],r[6])); m=np.unpackbits(np.load(f'{H}/big/L_a/{i}.npz')['m'])[:1<<20].reshape(1024,1024).astype(bool); fc=ink.face(V); ys,xs=np.nonzero(m)
    for _ in range(300):
        k=rng.integers(len(ys)); y,x=int(np.clip(ys[k]-64+rng.integers(-20,21),0,896)),int(np.clip(xs[k]-64+rng.integers(-20,21),0,896)); a=np.s_[y+16:y+112,x+16:x+112]
        if 1500<m[a].sum()<6500 and (b[y:y+128,x:x+128]==1).sum()==0 and np.isfinite(fc[a][m[a]]).mean()>.9: break
    f=f'{out}/bare_{j}.npz'
    if not os.path.exists(f): np.savez(f,p=ask(V,y,x),m=m[a],at=[i,y,x])
    q=np.load(f); s=[f'bare {q["p"][q["m"]].mean():+.2f}']
    for nm,par in sp.items():
        f=f'{out}/{nm}_{j}.npz'
        if not os.path.exists(f): np.savez(f,p=ask(ink.paint(V,m,dict(base,**fast.tup(par)),seed=j) if 'blur' not in par else plain(V,m,par['blur']),y,x))
        s.append(f'{nm} {np.load(f)["p"][q["m"]].mean()-q["p"][q["m"]].mean():+.2f}')
    print(j,' | '.join(s),f'{time.time()-t:.0f}s',flush=True)

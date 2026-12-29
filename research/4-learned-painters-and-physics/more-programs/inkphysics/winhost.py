"""winhost.py N: the strong net on made STROKES (not on whole areas): host patches of 1.6 mm without any real ink (windings it never learned), three made-up strokes each, for the second generator as filed (big/HOST: full skin on a share .1 to 1) and for film A (big/HOST3: strength .1 to .4). Log odds inside the stroke less the same px untouched; and the px 6 to 20 px beside it. -> big/WINHOST"""
import sys,os,json,time; sys.dont_write_bytecode=True; os.environ['OMP_NUM_THREADS']='1'; sys.path[:0]=['LABS/inkphysics/code','LABS/checks/work/runon/studio']
import numpy as np,torch; torch.set_num_threads(1); import studio as SU,patch as P,bench as BE; from scipy import ndimage as ndi
H=P.H; L=json.load(open(f'{H}/out/BARE92.json')); BAD={16,17,28,29,35,39,40,41,43,44,45,46}; S=SU.weights('cpu',torch.float32); out=f'{H}/big/WINHOST'; os.makedirs(out,exist_ok=True); t=time.time(); sets=sys.argv[2:] or ['HOST','HOST3']; n=0
def ask(V):
    q=torch.from_numpy(np.ascontiguousarray(V[:16,24:152,24:152]).astype(np.float32)[None]).clamp_(0,200).div_(255)
    with torch.inference_mode(): return SU.net(q,S)[0,16:112,16:112].numpy()
R=[]
for j,l in enumerate(L):
    if BE.wind(l[0]) in BAD or int(l[2])+int(l[4])>=5300: continue
    if not all(os.path.exists(f'{H}/big/{s}/{j}.npz') for s in sets): continue
    if n>=int(sys.argv[1]): break
    b=None
    for s in sets:
        z=np.load(f'{H}/big/{s}/{j}.npz')
        if 'bad' in z.files: continue
        f=f'{out}/{s}_{j}.npz'
        if not os.path.exists(f):
            if b is None: b=ask(z['C'])
            np.savez(f,b=b,**{f'p{v}':ask(z[f'V{v}']) for v in range(3)})
        o=np.load(f); b=o['b']
        for v in range(3):
            m=z[f'm{v}']; i=ndi.binary_erosion(m,iterations=2)[40:136,40:136]; r=ndi.distance_transform_edt(~m)[40:136,40:136]; r=(r>6)&(r<20)
            if i.sum()<150: continue
            R.append((s,j,float(z[f'share{v}']),float((o[f'p{v}']-b)[i].mean()),float((o[f'p{v}']-b)[r].mean()) if r.sum()>50 else np.nan,float(b[i].mean()),int(i.sum())))
    n+=1; print(j,l[0],' | '.join(f'{r[0]} share {r[2]:.2f} in {r[3]:+.2f} beside {r[4]:+.2f}' for r in R if r[1]==j),f'{time.time()-t:.0f}s',flush=True)
for s in sets:
    q=np.array([r[2:7] for r in R if r[0]==s]); 
    if not len(q): continue
    print(s,len(q),'strokes on',len({r[1] for r in R if r[0]==s}),'patches; bare inside %.2f'%q[:,3].mean())
    for a,b in ((0,.15),(.15,.25),(.25,.4),(.4,.6),(.6,1.01)):
        k=(q[:,0]>=a)&(q[:,0]<b)
        if k.sum(): print(f'   share {a}-{b}: {k.sum()} strokes, in {q[k,1].mean():+.2f} (spread {q[k,1].std():.2f}), beside {np.nanmean(q[k,2]):+.2f}')

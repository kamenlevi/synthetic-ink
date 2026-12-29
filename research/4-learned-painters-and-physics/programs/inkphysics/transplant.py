"""transplant.py: WHERE in the sheet is the mark the winner's net takes for ink? Real ink's papyrus is laid on a bare place in face coordinates (each column shifted so that the faces meet), only between given depths below the written face; the same with bare papyrus as control. If the skin alone carries it, 'skin' lights up; if the sheet below matters, only 'deep' or 'whole' do.
 transplant.py N -> big/TRANS/*.npz"""
import sys,os,json,time; sys.dont_write_bytecode=True; os.environ['OMP_NUM_THREADS']='1'; sys.path[:0]=['LABS/inkphysics/code','LABS/checks/work/runon/studio']
import numpy as np,torch; torch.set_num_threads(1); import studio as SU,patch as P,ink,bench as BE; from scipy import ndimage as ndi
H=P.H; W=json.load(open(f'{H}/out/OPEN_WINDOWS.json')); v={p:np.load(f'{P.A}/y139{p}/v.npy',mmap_mode='r') for p in 'abcd'}; rng=np.random.default_rng(8); LEARNED={16,17,28,29,35,39,40,41,43,44,45,46}; clean=[i for i,w in enumerate(W) if BE.wind(w[0]) not in LEARNED]; S=SU.weights('cpu',torch.float32); out=f'{H}/big/TRANS'; os.makedirs(out,exist_ok=True); N=160
def ask(V):
    q=torch.from_numpy(np.ascontiguousarray(V[:16,16:144,16:144]).astype(np.float32)[None]).clamp_(0,200).div_(255)
    with torch.inference_mode(): return SU.net(q,S)[0,16:112,16:112].numpy()
def face(V): f=ink.face(V.astype(np.float32)); ok=np.isfinite(f); return np.where(ok,f,ndi.gaussian_filter(np.where(ok,f,0),4)/(ndi.gaussian_filter(ok*1.,4)+1e-3)),ok
def place(kind):
    for _ in range(4000):
        i=clean[rng.integers(len(clean))]; r=W[i]; b=np.asarray(P.label(r[5],r[6])); y,x=rng.integers(0,1024-N,2); q=b[y:y+N,x:x+N]; c=q[32:128,32:128]
        if kind=='ink' and not ((c==1).mean()>.35 and (q==0).mean()<.6): continue
        if kind=='bare' and not (q==0).all(): continue
        V=np.asarray(v[r[5]][r[6]][:,y:y+N,x:x+N]); f,ok=face(V)
        if (V.min(0)==0).any() or ok[32:128,32:128].mean()<.9: continue
        return V.astype(np.float32),q,f,(i,int(y),int(x))
def lay(T,ft,A,fa,m,u0,u1):
    """columns of A laid on T so that the faces meet, between depths u0 and u1 (px below the face), inside mask m (soft)"""
    l=np.arange(17)[:,None,None]; u=ft[None]-l; z=np.clip(fa[None]-u,0,15.999); k=z.astype(int); y,x=np.indices(m.shape); B=A[k,y,x]*(1-z+k)+A[k+1,y,x]*(z-k); w=1/(1+np.exp(-(u-u0)/.25))/(1+np.exp((u-u1)/.25))*m[None]; return np.clip(np.rint(T*(1-w)+B*w),1,255)
t=time.time()
for j in range(int(sys.argv[1])):
    f=f'{out}/{j}.npz'
    if os.path.exists(f): continue
    I,li,fi,ai=place('ink'); T,_,ft,at=place('bare'); B,_,fb,ab=place('bare'); m=ndi.gaussian_filter((li==1).astype(np.float32),2); o=dict(m=(li==1)[32:128,32:128],lab=li[32:128,32:128],at=[ai,at,ab],real=ask(I),bare=ask(T))
    for nm,(a,b) in {'skin':(-2.,2.5),'deep':(2.5,12.),'whole':(-3.,12.)}.items(): o['ink_'+nm]=ask(lay(T,ft,I,fi,m,a,b)); o['bare_'+nm]=ask(lay(T,ft,B,fb,m,a,b))
    np.savez(f,**o); q=o['m']; print(j,'real ink %.2f | target bare %.2f |'%(o['real'][q].mean(),o['bare'][q].mean()),' '.join(f'{k}: ink {o["ink_"+k][q].mean():+.2f} bare {o["bare_"+k][q].mean():+.2f} |' for k in ('skin','deep','whole')),f'{time.time()-t:.0f}s',flush=True)

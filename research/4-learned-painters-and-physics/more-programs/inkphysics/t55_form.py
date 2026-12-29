"""t55_form.py N [strong]: FORM OR SPECTRUM? Real ink's skin (2 px outside to 2.5 px inside the written face, coarse scan, face coordinates) is laid on bare papyrus of another place, whole or changed; the answer of nets taught on real ink, less the untouched target.
 real      the skin as it is              scrambled  its pattern with random phases, the SAME for every depth: size at every wave and likeness between depths kept, form destroyed
 negated   its pattern turned dark for bright   pattern   real pattern on the target's own mean profile    mean  the target's own pattern, only the mean profile of ink
 bare, bare scr.  bare papyrus' skin from a third place, whole and scrambled (controls)    recipe 1, no-fine   made ink in the same outline
 small nets by default (N places); strong = the First Letters winner's net"""
import sys,os,json,time; sys.dont_write_bytecode=True; os.environ['OMP_NUM_THREADS']='1'; sys.path[:0]=['LABS/inkphysics/code','LABS/checks/work/runon/studio']; import numpy as np,torch,patch as P,ink,bench as BE,net as NN; from scipy import ndimage as ndi
torch.set_num_threads(1); H=P.H; STRONG='strong' in sys.argv; W=json.load(open(f'{H}/out/OPEN_WINDOWS.json')); v={p:np.load(f'{P.A}/y139{p}/v.npy',mmap_mode='r') for p in 'abcd'}; rng=np.random.default_rng(21 if not STRONG else 33); LEARNED={16,17,28,29,35,39,40,41,43,44,45,46}; pool=[i for i,w in enumerate(W) if not STRONG or BE.wind(w[0]) not in LEARNED]; N=160; U=np.arange(-3,6.01,.5)
if STRONG:
    import studio as SU; S=SU.weights('cpu',torch.float32)
    def ask(V):
        q=torch.from_numpy(np.ascontiguousarray(V[:16,16:144,16:144]).astype(np.float32)[None]).clamp_(0,200).div_(255)
        with torch.inference_mode(): return SU.net(q,S)[0,16:112,16:112].numpy()[None]
else:
    NET=[]
    for s in (1,2,3,4): n=NN.Net(); n.load_state_dict(torch.load(f'{H}/big/N/net_real_{s}.pt')); n.eval(); NET.append(n)
    def ask(V):
        x=NN.norm(torch.from_numpy(V[None,:,16:144,16:144].astype(np.float32)))
        with torch.inference_mode(): return np.stack([np.kron(n(x)[0,1:7,1:7].numpy(),np.ones((16,16))) for n in NET])
def face(V): f=ink.face(V.astype(np.float32)); ok=np.isfinite(f); return np.where(ok,f,ndi.gaussian_filter(np.where(ok,f,0),4)/(ndi.gaussian_filter(ok*1.,4)+1e-3)),ok
def place(kind):
    for _ in range(6000):
        i=pool[rng.integers(len(pool))]; r=W[i]; y,x=rng.integers(0,1024-N,2); q=np.asarray(P.label(r[5],r[6])[y:y+N,x:x+N]); c=q[32:128,32:128]
        if kind=='ink' and not ((c==1).mean()>.35 and (q==0).mean()<.75): continue
        if kind=='bare' and not (q==0).all(): continue
        V=np.asarray(v[r[5]][r[6]][:,y:y+N,x:x+N]); f,ok=face(V)
        if (V.min(0)==0).any() or ok[32:128,32:128].mean()<.9: continue
        return V.astype(np.float32),q,f
YY,XX=np.indices((N,N))
def cols(V,f): z=np.clip(f[None]-U[:,None,None],0,15.999); k=z.astype(int); return V[k,YY,XX]*(1-z+k)+V[k+1,YY,XX]*(z-k)          # the stack read at depths U below the face
def split(F,m):
    """mean profile inside m, pattern (waves under about 40 px) inside m"""
    w=ndi.gaussian_filter(m,8)+1e-3; sl=np.stack([ndi.gaussian_filter(q*m,8)/w for q in F]); return sl,(F-sl)*m
def scramble(p,m,seed):
    th=np.angle(np.fft.rfft2(np.random.default_rng(seed).standard_normal((N,N)))); q=np.fft.irfft2(np.fft.rfft2(p)*np.exp(1j*th)[None],s=(N,N)); i=m>.5; return q*(np.sqrt((p[:,i]**2).mean(1)/(q[:,i]**2).mean(1))[:,None,None])
def put(T,ft,G,m,a=-2.,b=2.5):
    """skin G (at depths U) laid on T in place of its own, soft in mask and depth"""
    u=ft[None]-np.arange(17)[:,None,None]; w=1/(1+np.exp(-(u-a)/.25))/(1+np.exp((u-b)/.25))*m[None]; zz=np.clip((u-U[0])/.5,0,len(U)-1.001); k=zz.astype(int); E=G[k,YY[None],XX[None]]*(1-zz+k)+G[k+1,YY[None],XX[None]]*(zz-k); return np.clip(np.rint(T*(1-w)+E*w),1,255)
I1=json.load(open(f'{H}/out/INK_0139.json')); I1['ownb']=tuple(I1['ownb']); IN=json.load(open(f'{H}/out/INK_NOFINE.json')); IN['ownb']=(); IN['patchrange']=tuple(IN['patchrange']); R=[]; t=time.time(); A=['real','scrambled','negated','pattern','mean','bare','bare scr.','recipe 1','no-fine']
for j in range(int(sys.argv[1])):
    I,li,fi=place('ink'); T,_,ft=place('bare'); Bv,_,fb=place('bare'); hard=(li==1); m=ndi.gaussian_filter(hard.astype(np.float32),2); FT,FI_,FB=cols(T,ft),cols(I,fi),cols(Bv,fb); sI,pI=split(FI_,m); sT,pT=split(FT,m); sB,pB=split(FB,m); mI,mT=[np.array([q[hard].mean() for q in F])[:,None,None] for F in (FI_,FT)]
    G=dict(zip(A[:7],(FI_,sI+scramble(pI,m,j),sI-pI,sT+pI,FT-mT+mI,FB,sB+scramble(pB,m,j+999)))); o=[ask(T)]+[ask(put(T,ft,G[a],m)) for a in A[:7]]; V8=T.astype(np.uint8); o+=[ask(ink.paint(V8,hard,q,j).astype(np.float32)) for q in (I1,IN)]+[ask(I)]
    q=ndi.binary_erosion(hard,iterations=2)[32:128,32:128]; bq=(li==0)[32:128,32:128]; o=np.array(o); R.append([(x[:,q].mean(1)-o[0][:,q].mean(1)) for x in o[1:-1]]+[o[-1][:,q].mean(1)-(o[-1][:,bq].mean(1) if bq.sum()>300 else np.nan)])
    if STRONG: print(j,' '.join(f'{a} {x[0]:+.2f}' for a,x in zip(A+['REAL PLACE'],R[-1])),f'{time.time()-t:.0f}s',flush=True)
R=np.array(R); n=len(R); print(n,'places',f'{time.time()-t:.0f}s; answer less untouched target, mean over nets (spread of places / root n); by net')
for k,a in enumerate(A+['REAL INK in its own window, less bare']): x=R[:,k]; g=np.isfinite(x[:,0]); print(f'  {a:38s} {x[g].mean():+.3f} +-{x[g].mean(1).std()/g.sum()**.5:.3f}   {x[g].mean(0).round(2).tolist()}')
np.savez(f'{H}/out/T55{"S" if STRONG else ""}.npz',R=R)

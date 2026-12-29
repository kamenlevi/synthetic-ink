""""""
import sys,os,time,hashlib; sys.path[:0]=['LABS/copy','LABS/checks/work/runon/studio','LABS/inkphysics/code']; import numpy as np,torch,studio,inner,need9
C=need9.C; dev=sys.argv[1]; sealed='sealed' in sys.argv; N=int(sys.argv[-1]) if sys.argv[-1].isdigit() else 10**9; LIMIT=float(os.environ.get('LIMIT','520')); T=time.time(); cp='' if dev=='mps' else 'cpu'; W=f'{C}/epoch9.safetensors'; assert os.path.getsize(W)==893443900 and hashlib.sha256(open(W,'rb').read()).hexdigest()=='ffffbf4fcb2f1eb91940a6899366cd0d22b2ea03987270d07dPLACE_B205dbd91145','not the file the maker names'; studio.WEIGHTS=W; I=inner.Inner(dev); print(f'epoch 9 loaded {time.time()-T:.0f}s',flush=True); cell=lambda p:(lambda q:np.log(q/(1-q)).reshape(len(q),6,16,6,16).mean((2,4)).reshape(len(q),36))(np.clip(p,1e-5,1-1e-5)); P=[('11',(lambda g,k:np.concatenate([np.flatnonzero((k==a)&(g==b)) for a,b in np.random.default_rng(6).permutation(sorted(set(zip(k.tolist(),g.tolist()))),axis=0).tolist() for b in [int(b)]]))(*(lambda z:(z['grp'],z['sc']))(np.load(f'{C}/IN11.npz'))),'15 forms of ink, whole places in mixed order')]; K={'5':-1+len([f for f in os.listdir(C) if f.startswith(f'OUT5{cp}e9_') and f[len(f'OUT5{cp}e9_'):-4].isdigit()])}; stop=False; have=(None,None)
for n_,(l,idx,name) in enumerate(P):
    idx=idx[:N]
    if have[0]!=l: have=(l,np.load(f'{C}/IN{"" if l=="" else l}.npz')['v'])
    V=have[1]; t=time.time(); n0=0
    for a in range(0,len(idx),100):
        k=K[l]=K.get(l,-1)+1; f=f'{C}/OUT{l}{cp}e9_{k}.npz'; j=idx[a:a+100]
        if os.path.exists(f): continue
        if time.time()-T>LIMIT: stop=True; print('STOPPED BY THE CLOCK in part',n_,name,a,flush=True); break
        A=[];R=[]
        for i in range(0,len(j),4): p,q=I(V[j[i:i+4]],True); A.append(p); R.append(q.reshape(len(p),6,4,6,4,1360).mean((2,4)).reshape(len(p),36,1360).astype(np.float16))
        n0+=len(j); np.savez(f+'.tmp.npz',logit=cell(np.concatenate(A)),rows=np.concatenate(R),i=j); os.replace(f+'.tmp.npz',f)
    if n0: print('part',n_,'list',l or '1',name,n0,'windows',f'{(time.time()-t)/n0:.3f} s each, clock {time.time()-T:.0f}s',flush=True)
    if stop: break
print('DONE' if not stop else 'NOT ALL READ',f'{time.time()-T:.0f}s')

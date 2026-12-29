"""hostcache.py HOSTS: face and de-sharpened matter of a host patch, kept for the scans of forms -> big/SCAN2/host_<j>.npz"""
import sys,time,os,json; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,fineink as FI,mach as M,patch as P,surf as SF
H=P.H; L=json.load(open(f'{H}/out/BARE92.json')); os.makedirs(f'{H}/big/SCAN2',exist_ok=True); t=time.time()
for j in [int(k) for k in sys.argv[1].split(',')]:
    c=f'{H}/big/SCAN2/host_{j}.npz'
    if os.path.exists(c): continue
    z=np.load(f'{H}/big/HOST/{j}.npz'); d=np.load(M.pf(L[j])); F=d['F2']; h,w=F.shape[1]//2*2,F.shape[2]//2*2; F=F[:,:h,:w]; _,bot=SF.faces(SF.binned(F.astype(np.float32)),68.,54.-z['sh'][0]*9.362/2.399); np.savez(c+'.part.npz',face=np.kron(bot,np.ones((2,2))).astype(np.float32),RHO=FI.matter2(F)[0].astype(np.float16)); os.replace(c+'.part.npz',c); print(j,f'{time.time()-t:.0f}s',flush=True)

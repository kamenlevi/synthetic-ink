"""make2.py K N SPEC.json: calculated ink with the parameter sets of SPEC {name: par} on the SAME outlines and windows as big/L_a (bare papyrus only). -> big/V_<name>/<i>.npz (Y 42 numbers a cell, M film mass a cell)"""
import sys,os,time,json; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import numpy as np,patch as P,feats as FE,ink
def tup(p): return {k:(tuple(tuple(x) if isinstance(x,list) else x for x in v) if isinstance(v,list) else v) for k,v in p.items()}
if __name__=='__main__':
    k,n,sp=int(sys.argv[1]),int(sys.argv[2]),json.load(open(sys.argv[3])); W=json.load(open(f'{P.H}/out/OPEN_WINDOWS.json')); v={p:np.load(f'{P.A}/y139{p}/v.npy',mmap_mode='r') for p in 'abcd'}; t=time.time(); idx=sp.pop('_windows'); 
    for i in idx[k::n]:
        z=np.load(f'{P.H}/big/L_a/{i}.npz'); m=np.unpackbits(z['m'])[:1024*1024].reshape(1024,1024).astype(bool); r=W[i]; V=None
        for q,par in sp.items():
            os.makedirs(f'{P.H}/big/V_{q}',exist_ok=True); f=f'{P.H}/big/V_{q}/{i}.npz'
            if os.path.exists(f): continue
            if V is None: V=np.asarray(v[r[5]][r[6]])
            d,M,fc=ink.change(V,m,tup(par),seed=i); Q=np.where(V>0,np.where(np.abs(d)<.02,V,np.clip(np.rint(V+d),1,255)),0).astype(np.uint8); Y,_=FE.raw(Q); np.savez(f+'.part.npz',Y=Y.astype(np.float32),M=M.reshape(64,16,64,16).mean((1,3)).astype(np.float32)); os.replace(f+'.part.npz',f)
    print('DONE',k,f'{time.time()-t:.0f}s')

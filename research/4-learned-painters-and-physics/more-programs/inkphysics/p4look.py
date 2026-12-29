"""p4look.py SPEC.json K N [blocks]: test B on PHerc Paris 4 (2.4 um scan averaged to 9.6): calculated ink at random places of the open surfaces (the some shut windows are left out; no label is read); 42 numbers, painted less unpainted. -> big/P4/<spec>_<b>.npy"""
import sys,os,json,time; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,feats as FE,ink,strokes as ST,fast,pub,bench as BE; import feat4 as F4,io4; from scipy import ndimage as ndi
H=pub.H; os.makedirs(f'{H}/big/P4',exist_ok=True); shut=json.load(open('LABS/layout/LIST_5c5.json'))['shut']; sp=json.load(open(sys.argv[1])); k,n,nb=int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]) if len(sys.argv)>4 else 10; rng=np.random.default_rng(17); L=[]
for s in io4.SEGS:
    g=io4.grid(s); by,bx=g.shape[0]//8,g.shape[1]//8
    for y in range(by):
        for x in range(bx):
            if g[y*8:y*8+8,x*8:x*8+8].mean()>.95 and not any(a==s and abs(b-y*1024)<1200 and abs(c-x*1024)<1200 for a,b,c in shut.values()): L.append((s,y,x))
rng.shuffle(L); L=L[:nb]; t=time.time()
for j in range(k,len(L),n):
    s,y,x=L[j]; f=f'{H}/big/P4/base_{j}.npz'; V=None
    if not os.path.exists(f): V=np.clip(np.rint(F4.block(F4.Cache(s),int(y),int(x))[:,32:-32,32:-32]),0,255).astype(np.uint8); X,nn=FE.raw(V); m,_=ST.lay(V.min(0)>0,np.random.default_rng([5,j]),want=.08*1024*1024); np.savez(f,V=V,X=X,n=nn,m=m)
    z=np.load(f); V,X,ok,m=z['V'],z['X'],ndi.binary_erosion(z['n']>.9),z['m']
    for q,par in sp.items():
        g=f'{H}/big/P4/{q}_{j}.npz'
        if os.path.exists(g): continue
        d,M,fc=ink.change(V,m,fast.tup(par),seed=j); Y,_=FE.raw(np.where(V>0,np.clip(np.rint(V+d),1,255),0).astype(np.uint8)); np.savez(g,Y=Y,face=np.isfinite(fc).mean(),d=d[:,m].mean(1))
    print(j,s,y,x,f'{time.time()-t:.0f}s',flush=True)
print('DONE',k)

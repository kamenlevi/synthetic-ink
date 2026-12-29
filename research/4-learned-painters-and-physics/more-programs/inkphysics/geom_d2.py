"""geom_d2.py K N: the sheet's plain geometry a cell (as geom.py) for the windows of PHerc 0009B and 0841 used in test D2; scan only, no label read -> big/D2/G_<pack>_<i>.npz"""
import sys,os; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,surf as SF,pub
H=pub.H; A='DISK/Prizes/atra9'; k,n=int(sys.argv[1]),int(sys.argv[2]); c=lambda a:a.reshape(64,16,64,16).mean((1,3)); L=[(p,i,t) for p,m,t in (('new0841a',35,82.5),('new0009b',150,80.5),('new0009b2',70,80.5)) for i in range(m)]; v={p:np.load(f'{A}/{p}/v.npy',mmap_mode='r') for p in ('new0841a','new0009b','new0009b2')}
for p,i,t in L[k::n]:
    f=f'{H}/big/D2/G_{p}_{i}.npz'
    if os.path.exists(f): continue
    V=np.asarray(v[p][i]).astype(np.float32); top,bot=SF.faces(V,t,7.5,reach=5,blur=(.5,.6,.6)); ok=np.isfinite(top)&(V.min(0)>0); s=c(ok*1.)+1e-3; m=lambda a:c(np.where(ok,a,0))/s; b,q=m(bot),m(top); d=t-78; np.savez(f,G=np.stack([s,b,q,m(bot-top),np.sqrt(np.maximum(m(bot**2)-b*b,0)),np.sqrt(np.maximum(m(top**2)-q*q,0)),m((bot-top<3.5)*1.),c(np.clip(V-45-d,0,None).sum(0)),c((np.clip(V-60-d,0,None).sum(0)<60)*1.)],-1).astype(np.float32))
print('DONE',k)

"""feat_shut.py K N: 42 numbers and the sheet's shape a cell for the LIST_aaf half's windows. Reads v.npy and names only: no label file (b0, y0, m0, shut, faint) is opened here."""
import sys,os,json,time; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import numpy as np,feats as FE,surf as SF,pub
H=pub.H; A='DISK/Prizes/atra9'; k,n=int(sys.argv[1]),int(sys.argv[2]); N={p:json.load(open(f'{A}/y139{p}/names.json')) for p in 'abcd'}; S=sorted({r['seg'] for p in N for r in N[p]})[1::2]; L=[(p,i,r['seg'],r['y0'],r['x0']) for p in 'abcd' for i,r in enumerate(N[p]) if r['seg'] in S]; json.dump(L,open(f'{H}/out/LIST_9c4.json','w')); v={p:np.load(f'{A}/y139{p}/v.npy',mmap_mode='r') for p in 'abcd'}; os.makedirs(f'{H}/big/S',exist_ok=True); c=lambda a:a.reshape(64,16,64,16).mean((1,3)); t=time.time()
for j in range(k,len(L),n):
    f=f'{H}/big/S/{j}.npz'
    if os.path.exists(f): continue
    p,i=L[j][:2]; V=np.asarray(v[p][i]); X,nn=FE.raw(V); W=V.astype(np.float32); top,bot=SF.faces(W,78.,7.5,reach=5,blur=(.5,.6,.6)); ok=np.isfinite(top)&(V.min(0)>0); s=c(ok*1.)+1e-3; m=lambda a:c(np.where(ok,a,0))/s; b,q=m(bot),m(top); G=np.stack([s,b,q,m(bot-top),np.sqrt(np.maximum(m(bot**2)-b*b,0)),np.sqrt(np.maximum(m(top**2)-q*q,0)),m((bot-top<3.5)*1.),c(np.clip(W-45,0,None).sum(0)),c((np.clip(W-60,0,None).sum(0)<60)*1.)],-1); np.savez(f,X=X.astype(np.float32),n=nn.astype(np.float32),G=G.astype(np.float32))
    if j%60<n: print(j,'of',len(L),f'{time.time()-t:.0f}s',flush=True)
print('DONE',k)

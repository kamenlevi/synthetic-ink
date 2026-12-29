"""lesson_small.py S: crops for the pixel net from the few real strokes of lot S (out/LOTS_D3.json, 1,440 cells): 1,500 crops round real ink and 1,500 bare ones of the same windows, as net_lesson.py draws them -> big/N/small<S>_x.npy"""
import sys,json; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,patch as P
s=int(sys.argv[1]); H=P.H; W=json.load(open(f'{H}/out/OPEN_WINDOWS.json')); v={p:np.load(f'{P.A}/y139{p}/v.npy',mmap_mode='r') for p in 'abcd'}; rng=np.random.default_rng([s,5]); X=[];Y=[];M=[]; lot=json.load(open(f'{H}/out/LOTS_D3.json'))['1440'][s-1]['windows']; Z={i:np.load(f'{H}/big/L_a/{i}.npz') for i in lot}; on={i:(z['I']>.6)&(z['I']+z['J']>.9)&(z['n']>.9) for i,z in Z.items()}; tot=sum(o.sum() for o in on.values())
def crop(V,yl,mk,cy,cx): y=int(np.clip((cy-64)//16*16,0,896)); x=int(np.clip((cx-64)//16*16,0,896)); a,b=y//16,x//16; return V[:,y:y+128,x:x+128],yl[a:a+8,b:b+8],mk[a:a+8,b:b+8]
for i in lot:
    z=Z[i]; r=W[i]; V=np.asarray(v[r[5]][r[6]]); o=on[i]; bare=(z['J']>.9)&(z['I']<.02)&(z['n']>.9); yl=o.astype(np.float32); mk=(o|bare).astype(np.float32); ys,xs=np.nonzero(o); by,bx=np.nonzero(bare)
    for _ in range(int(round(1500*o.sum()/tot))):
        j=rng.integers(len(ys)); a,b,c=crop(V,yl,mk,ys[j]*16+8+rng.integers(-44,45),xs[j]*16+8+rng.integers(-44,45)); X.append(a);Y.append(b);M.append(c); j=rng.integers(len(by)); a,b,c=crop(V,yl,mk,by[j]*16+8,bx[j]*16+8); X.append(a);Y.append(b);M.append(c)
np.save(f'{H}/big/N/small{s}_x.npy',np.array(X,np.uint8)); np.savez(f'{H}/big/N/small{s}_y.npz',Y=np.array(Y,np.float32),M=np.array(M,np.float32)); print('small',s,len(lot),'windows',int(tot),'inked cells',len(X),'crops')

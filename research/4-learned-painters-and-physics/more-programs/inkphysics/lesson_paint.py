"""lesson_paint.py NAME RECIPE.json N SEED: a lesson for picture nets from ink.py alone, on MANY sheets: strokes made up by rule on bare papyrus of open windows (no real ink within reach of a crop), each crop with and without the ink. Unlike net_lesson.py the strokes are laid anew everywhere the labels allow, so the papyrus never repeats. -> big/N/<NAME>_x.npy, _y.npz"""
import sys,os,json,time; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,patch as P,ink,strokes as ST; from scipy import ndimage as ndi
name,rec,n,seed=sys.argv[1],json.load(open(sys.argv[2])),int(sys.argv[3]),int(sys.argv[4]); rec={k:tuple(v) if isinstance(v,list) else v for k,v in rec.items()}; H=P.H; W=json.load(open(f'{H}/out/OPEN_WINDOWS.json')); v={p:np.load(f'{P.A}/y139{p}/v.npy',mmap_mode='r') for p in 'abcd'}; r=np.random.default_rng([seed,57]); L=[int(f[:-4]) for f in os.listdir(f'{H}/big/L_a')]; L.sort(); X=[];Y=[];M=[]; t=time.time(); N=176; used=0; order=r.permutation(L)
for i in np.tile(order,6):
    if len(X)>=n: break
    z=np.load(f'{H}/big/L_a/{i}.npz'); bare=(z['J']>.9)&(z['I']<.02)&(z['n']>.9); ink_=(z['I']>0)|(z['I']+z['J']<.3)          # cells of 16 px
    s=ndi.uniform_filter(bare*1.,11,mode='constant'); no=ndi.maximum_filter(ink_,11,mode='constant',cval=True); c=np.argwhere((s>.9)&~no)
    if not len(c): continue
    w=W[i]; y,x=c[r.integers(len(c))]; y0,x0=int(np.clip(y*16+8-N//2,0,1024-N))//16*16,int(np.clip(x*16+8-N//2,0,1024-N))//16*16; V=np.asarray(v[w[5]][w[6]][:,y0:y0+N,x0:x0+N])
    m=np.zeros((N,N),bool); q=ST.one(r,360)>0; a,b=q.shape; ya,xa=int(r.integers(max(8,20-a//2),max(9,150-a//2))),int(r.integers(max(8,20-b//2),max(9,150-b//2))); q=q[:N-ya,:N-xa]; m[ya:ya+q.shape[0],xa:xa+q.shape[1]]=q; on=m.reshape(11,16,11,16).mean((1,3))>.9; off=m.reshape(11,16,11,16).mean((1,3))==0; ok=z['n'][y0//16:y0//16+11,x0//16:x0//16+11]>.9
    if on.sum()<5: continue
    Q=ink.paint(V,m,rec,int(r.integers(1<<30))); k=0
    for a,b in r.permutation([(i_,j_) for i_ in range(4) for j_ in range(4)]):
        g=on[a:a+8,b:b+8]
        if g[1:7,1:7].sum()<2: continue
        mk=((g|off[a:a+8,b:b+8])&ok[a:a+8,b:b+8]).astype(np.float32); c_=np.s_[:,a*16:a*16+128,b*16:b*16+128]; X.append(Q[c_]); Y.append(g.astype(np.float32)); M.append(mk); X.append(V[c_]); Y.append(g*0.); M.append(mk); k+=1
        if k==2: break
    used+=1
np.save(f'{H}/big/N/{name}_x.npy',np.array(X,np.uint8)); np.savez(f'{H}/big/N/{name}_y.npz',Y=np.array(Y,np.float32),M=np.array(M,np.float32)); print(name,len(X),'crops from',used,'strokes, inked cells',int(np.sum(Y)),f'{time.time()-t:.0f}s')

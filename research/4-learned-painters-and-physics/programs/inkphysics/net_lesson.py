"""net_lesson.py NAME KIND [SPEC-entry or par file] [crops]: lessons for the small net. KIND calc: calculated strokes on bare papyrus of the 60 lesson windows and the same crops bare; KIND real: real ink of whole open windows by lot (seed) until as many inked cells as the calculated lesson, and as many bare crops of the same windows."""
import sys,os,json,time; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import numpy as np,patch as P,ink,feats as FE,fast
name,kind,par,n,seed=sys.argv[1],sys.argv[2],sys.argv[3],int(sys.argv[4]),int(sys.argv[5]); H=P.H; W=json.load(open(f'{H}/out/OPEN_WINDOWS.json')); v={p:np.load(f'{P.A}/y139{p}/v.npy',mmap_mode='r') for p in 'abcd'}; rng=np.random.default_rng([seed,3]); X=[];Y=[];M=[]; t=time.time()
def crop(V,yl,mk,cy,cx): y=int(np.clip((cy-64)//16*16,0,896)); x=int(np.clip((cx-64)//16*16,0,896)); a,b=y//16,x//16; return V[:,y:y+128,x:x+128],yl[a:a+8,b:b+8],mk[a:a+8,b:b+8]
if kind=='calc':
    idx=json.load(open(f'{H}/out/SPEC2.json'))['_windows']; p=fast.tup(json.load(open(par)) if par.endswith('INK_0139.json') else json.load(open(par.split(':')[0]))[par.split(':')[1]]); info=[]
    for i in idx:
        z=np.load(f'{H}/big/L_a/{i}.npz'); info.append(int((z['full']>.9).sum()))
    tot=sum(info)
    for i,c in zip(idx,info):
        k=int(round(n/2*c/tot))
        if not k: continue
        z=np.load(f'{H}/big/L_a/{i}.npz'); m=np.unpackbits(z['m'])[:1<<20].reshape(1024,1024).astype(bool); r=W[i]; V=np.asarray(v[r[5]][r[6]]); d,Mm,_=ink.change(V,m,p,seed=i); Q=np.where(V>0,np.where(np.abs(d)<.02,V,np.clip(np.rint(V+d),1,255)),0).astype(np.uint8); yl=(z['full']>.9).astype(np.float32); bare=(z['J']>.9)&(z['I']<.02)&~z['near']; mk=((yl>0)|bare).astype(np.float32)*(z['n']>.9); ys,xs=np.nonzero(m); s=rng.integers(0,len(ys),k)
        on=(z['I']>0).astype(np.float32); on=np.maximum(on,(z['I']+z['J']<.3)*0)
        for q in s:
            for _ in range(60):          # no crop in which real ink can be seen
                cy,cx=ys[q]+rng.integers(-36,37),xs[q]+rng.integers(-36,37)
                if crop(V,on,mk,cy,cx)[1].sum()==0: break
                q=rng.integers(len(ys))
            else: continue
            a,b,c_=crop(Q,yl,mk,cy,cx); X.append(a); Y.append(b); M.append(c_); a,b,c_=crop(V,yl*0,mk,cy,cx); X.append(a); Y.append(b); M.append(c_)
else:
    idx=json.load(open(f'{H}/out/SPEC2.json'))['_windows']; want=sum(int((np.load(f'{H}/big/L_a/{i}.npz')['full']>.9).sum()) for i in idx); L=[int(f[:-4]) for f in os.listdir(f'{H}/big/L_a')]; L.sort(); k=0; use=[]
    for i in rng.permutation(L):
        z=np.load(f'{H}/big/L_a/{i}.npz'); a=((z['I']>.6)&(z['I']+z['J']>.9)&(z['n']>.9)).sum()
        if a<10 and k+a<want*.98: continue
        use.append((int(i),int(a))); k+=a
        if k>=want: break
    use.sort(key=lambda u:-int(((np.load(f'{H}/big/L_a/{u[0]}.npz')['J']>.9)).sum()>50)); keep=None; print('real windows',len(use),'inked cells',k,'wanted',want); 
    for i,c in use:
        q=int(round(n/2*c/k)); r=W[i]; V=np.asarray(v[r[5]][r[6]]); z=np.load(f'{H}/big/L_a/{i}.npz'); on=(z['I']>.6)&(z['I']+z['J']>.9); bare=(z['J']>.9)&(z['I']<.02); yl=on.astype(np.float32); mk=((on|bare)&(z['n']>.9)).astype(np.float32); ys,xs=np.nonzero(on); by,bx=np.nonzero(bare&(z['n']>.9)); keep=(V,yl,mk,by,bx) if len(by) else keep          # a window without bare papyrus borrows the bare crops of the one before
        for _ in range(q):
            j=rng.integers(len(ys)); a,b,c_=crop(V,yl,mk,ys[j]*16+8+rng.integers(-44,45),xs[j]*16+8+rng.integers(-44,45)); X.append(a);Y.append(b);M.append(c_)
            v_,y_,m_,b1,b2=keep; j=rng.integers(len(b1)); a,b,c_=crop(v_,y_,m_,b1[j]*16+8,b2[j]*16+8); X.append(a);Y.append(b);M.append(c_)
X=np.array(X,np.uint8); os.makedirs(f'{H}/big/N',exist_ok=True); np.save(f'{H}/big/N/{name}_x.npy',X); np.savez(f'{H}/big/N/{name}_y.npz',Y=np.array(Y,np.float32),M=np.array(M,np.float32)); print(name,X.shape,'inked cells',int(np.sum(Y)),f'{time.time()-t:.0f}s')

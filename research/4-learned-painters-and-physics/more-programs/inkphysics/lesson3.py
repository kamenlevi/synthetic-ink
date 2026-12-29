"""lesson3.py NAME RECIPE.json ITEMS SEED [habit]: lessons for picture nets from ink.py alone, on papyrus that never repeats. Every item is three crops of 128 px: a made-up stroke, the same place without it (its twin), and another bare place of the same window. With 'habit' the strokes are laid where real labels tend to sit: of 24 tries a place is drawn, the pull set so that the inked cells really show it, by the four shape numbers of habit.py (thicker .25, less often thin .22, heavier .19, fewer holes .17, in spreads of a bare cell). No real ink within reach of any crop. -> big/N/<NAME>_x.npy [items*3,17,128,128], _y.npz"""
import sys,os,json,time; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,patch as P,ink,strokes as ST,bench as BE,habit as HA,rd,face2 as F2; from scipy import ndimage as ndi
name,rec,n,seed=sys.argv[1],json.load(open(sys.argv[2])),int(sys.argv[3]),int(sys.argv[4]); FC={}; (rec,FC)=(list(rec.values())[0][0],list(rec.values())[0][1]) if isinstance(list(rec.values())[0],list) and isinstance(list(rec.values())[0][0],dict) else (rec,FC);          # a SPEC file {name: [recipe, {kind, shift}]} brings its own face
HAB='habit' in sys.argv; DRYH='dry' in sys.argv; rec={k:tuple(x) if isinstance(x,list) else x for k,x in rec.items()}; H=P.H; W=json.load(open(f'{H}/out/OPEN_WINDOWS.json')); v={p:(lambda p:type('W',(),{'__getitem__':lambda s_,i:rd.win(f'{P.A}/y139{p}/v.npy',i)})())(p) for p in 'abcd'}; r=np.random.default_rng([seed,57]); L=sorted(int(f[:-4]) for f in os.listdir(f'{H}/big/L_a') if os.path.exists(f'{H}/big/G/{f}')); X=[];Y=[];M=[]; t=time.time(); N=176; used=0; TG=np.array([.25,-.22,.19,-.17]); S={}
def window(i):
    if i not in S:
        z=np.load(f'{H}/big/L_a/{i}.npz'); ok=z['n']>.9; bare=(z['J']>.9)&(z['I']<.02)&ok; ink_=(z['I']>0)|(z['I']+z['J']<.3); G=np.load(f'{H}/big/G/{i}.npz')['G']; o=ndi.binary_erosion(np.pad(ok,1,constant_values=True))[1:-1,1:-1]; g=BE.smooth(G-G[o].mean(0),o)[...,HA.USE] if o.any() else np.zeros((64,64,4)); c=np.argwhere((ndi.uniform_filter(bare*1.,11,mode='constant')>.9)&~ndi.maximum_filter(ink_,11,mode='constant',cval=True)); S[i]=dict(ok=ok,bare=bare,g=g,c=c)
    return S[i]
f_=f'{H}/out/HABIT_L.npz'
if HAB:
    if os.path.exists(f_): q=np.load(f_); l,sd=q['l'],q['sd']
    else: gb=np.concatenate([window(i)['g'][window(i)['bare']] for i in L]); sd=gb.std(0); _,l=HA.weights(gb/sd-(gb/sd).mean(0),TG); np.savez(f_,l=l,sd=sd)
KA=float(os.environ.get('KAPPA','9')); shift=[]
for i in np.tile(r.permutation(L),30):
    if len(X)>=3*n: break
    w=window(i)
    if len(w['c'])<3: continue
    e=W[i]; best=[]
    for _ in range(24 if HAB else 1):
        y,x=w['c'][r.integers(len(w['c']))]; y0,x0=int(np.clip(y*16+8-N//2,0,1024-N))//16*16,int(np.clip(x*16+8-N//2,0,1024-N))//16*16; m=np.zeros((N,N),bool); q=ST.one(r,360)>0; a,b=q.shape; ya,xa=int(r.integers(max(8,20-a//2),max(9,150-a//2))),int(r.integers(max(8,20-b//2),max(9,150-b//2))); q=q[:N-ya,:N-xa]; m[ya:ya+q.shape[0],xa:xa+q.shape[1]]=q; sh=m.reshape(11,16,11,16).mean((1,3)); on=sh>.9
        if on.sum()<5: continue
        g=w['g'][y0//16:y0//16+11,x0//16:x0//16+11][on].mean(0) if HAB else np.zeros(4); best.append((float(g/sd@l)*KA if HAB else 0.,y0,x0,m,sh,on,g))
    if not best: continue
    p=np.exp(np.array([b[0] for b in best])-max(b[0] for b in best)); _,y0,x0,m,sh,on,g=best[r.choice(len(best),p=p/p.sum())]; 
    if DRYH: shift+=[g/sd]*int(on.sum()); used+=1; X+=[0]*6; continue
    whole=v[e[5]][e[6]]; V=whole[:,y0:y0+N,x0:x0+N].copy()
    if (V.min(0)==0).mean()>.1: continue
    ok=w['ok'][y0//16:y0//16+11,x0//16:x0//16+11]; sd_=int(r.integers(1<<30)); Q=ink.paint(V,m,rec,sd_) if not FC else (lambda d:np.where(V>0,np.where(np.abs(d)<.02,V,np.clip(np.rint(V+d),1,255)),0).astype(np.uint8))(ink.change(V,m,rec,sd_,f=(F2.half(V,78.)[0]+FC.get('shift',0.)).astype(np.float32))[0]); k=0; shift+=[g/sd]*int(on.sum()) if HAB else []; by=np.argwhere(w['bare'])
    for a,b in r.permutation([(i_,j_) for i_ in range(4) for j_ in range(4)]):
        o=on[a:a+8,b:b+8]
        if o[1:7,1:7].sum()<2: continue
        s=np.s_[:,a*16:a*16+128,b*16:b*16+128]; mk=((o|(sh[a:a+8,b:b+8]==0))&ok[a:a+8,b:b+8]).astype(np.float32); cy,cx=by[r.integers(len(by))]*16+8; c0,c1=int(np.clip(cy-64,0,896))//16*16,int(np.clip(cx-64,0,896))//16*16; X+=[Q[s],V[s],whole[:,c0:c0+128,c1:c1+128].copy()]; Y+=[o.astype(np.float32),o*0.,o*0.]; M+=[mk,mk,w['bare'][c0//16:c0//16+8,c1//16:c1//16+8].astype(np.float32)]; k+=1
        if k==2: break
    used+=1
if DRYH: print('pull',KA,'shape of the places',np.mean(shift,0).round(2).tolist(),'asked',TG.tolist(),f'{time.time()-t:.0f}s'); sys.exit()
np.save(f'{H}/big/N/{name}_x.npy',np.array(X[:3*n],np.uint8)); np.savez(f'{H}/big/N/{name}_y.npz',Y=np.array(Y[:3*n],np.float32),M=np.array(M[:3*n],np.float32)); print(name,len(X)//3,'items from',used,'strokes on',len(S),'windows',f'{time.time()-t:.0f}s','' if not HAB else f'shape of the places {np.mean(shift,0).round(2).tolist()} (asked {TG.tolist()})')

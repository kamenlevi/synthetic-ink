"""fast.py SPEC.json [windows]: look (42 numbers) of calculated ink laid on ALL bare papyrus of a few windows, painted less unpainted at the same cells; against real ink's look, whole and less the sheet's shape. Three processes at most by K N."""
import sys,os,json,time; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import numpy as np,patch as P,feats as FE,ink,bench as BE; from scipy import ndimage as ndi
tup=lambda p:{k:(tuple(tuple(x) if isinstance(x,list) else x for x in v) if isinstance(v,list) else v) for k,v in p.items()}
def pick(n=12):
    W=json.load(open(f'{P.H}/out/OPEN_WINDOWS.json')); r=np.random.default_rng(9); c=[i for i,w in enumerate(W) if w[8]>.45]; r.shuffle(c); return [int(i) for i in c[:n]],W
if __name__=='__main__':
    sp=json.load(open(sys.argv[1])); k,n,nw=int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]) if len(sys.argv)>4 else 12; idx,W=pick(nw); sd=np.load(f'{P.H}/out/LOOK_a.npz')['sd']; v={p:np.load(f'{P.A}/y139{p}/v.npy',mmap_mode='r') for p in 'abcd'}; out=f'{P.H}/big/FAST'; os.makedirs(out,exist_ok=True)
    for i in idx[k::n]:
        r=W[i]; V=None
        for q,par in sp.items():
            f=f'{out}/{q}_{i}.npy'
            if os.path.exists(f): continue
            if V is None: V=np.asarray(v[r[5]][r[6]]); b=np.asarray(P.label(r[5],r[6])); B=ndi.binary_erosion((b==0)&(V.min(0)>0),iterations=3); X,nn=FE.raw(V); ok=ndi.binary_erosion(nn>.9); c=ok&(B.reshape(64,16,64,16).mean((1,3))>.95); m0=X[ok].mean(0)
            d,_,_=ink.change(V,B,tup(par),seed=i); Y,_=FE.raw(np.where(V>0,np.clip(np.rint(V+d),1,255),0).astype(np.uint8)); z=lambda A:BE.smooth(np.clip((A-m0)/sd,-3,3),ok); np.save(f,np.r_[(z(Y)-z(X))[c].mean(0),c.sum()].astype(np.float32))
    print('DONE',k)
def show(names,idx,real=None):
    H=P.H; z=np.load(f'{H}/out/LOOK_a.npz'); whole=z['real']; er=z['err']; left=np.load(f'{H}/out/LEFT.npy'); keep=[(k,g) for k in (0,1,2,3,4,5,6) for g in range(6)]
    print('real, whole      ',' | '.join(' '.join(f'{whole[6*k+g]:+.2f}' for g in range(1,5)) for k in (0,2,4,5,6))); print('real, less shape ',' | '.join(' '.join(f'{left[6*k+g]:+.2f}' for g in range(1,5)) for k in (0,2,4,5,6)),'   (grey | w6 | w24 | like6 | like12; layers 3-5 6-8 9-11 12-13)')
    for q in names:
        A=np.array([np.load(f'{H}/big/FAST/{q}_{i}.npy') for i in idx if os.path.exists(f'{H}/big/FAST/{q}_{i}.npy')]); m=np.average(A[:,:-1],axis=0,weights=A[:,-1]); a=float(m@left/(m@m)); print(f'{q:17s}',' | '.join(' '.join(f'{m[6*k+g]:+.2f}' for g in range(1,5)) for k in (0,2,4,5,6)),f'  likeness to less shape {m@left/np.sqrt((m@m)*(left@left)):+.3f}, times {a:.1f} for the best size')

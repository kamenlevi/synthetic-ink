"""test_plates.py: does lay() keep what its page says? On two bare places of PHerc 0139 and one each of 0841 and 0009B (open packs). About a minute of one core."""
import os,sys,time,json; os.environ.setdefault('OMP_NUM_THREADS','1'); sys.dont_write_bytecode=True; HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE); import numpy as np,plates as Q; from scipy import ndimage as ndi
AT='DISK/Prizes/atra9'; bad=0
def ok(t,c):
    global bad; bad+=not c; print('PASS' if c else 'FAIL',t,flush=True)
def bare(p,b,n,r,near=None):
    """a square of n px without a label within 8 px of it"""
    v=np.load(f'{AT}/{p}/v.npy',mmap_mode='r'); l=np.load(f'{AT}/{p}/{b}.npy',mmap_mode='r')
    for i in r.permutation(len(v)):
        L=np.asarray(l[i])!=0; c=np.pad(np.cumsum(np.cumsum(L.astype(np.int32),0),1),((1,0),(1,0))); y,x=np.nonzero((c[n:,n:]-c[:-n,n:]-c[n:,:-n]+c[:-n,:-n])==0)
        if len(y): j=int(r.integers(len(y))); V=np.asarray(v[i][:,y[j]:y[j]+n,x[j]:x[j]+n]).copy(); G=Q.ground(V,None,7.5); m=stroke(n)
        else: continue
        if (V>0).all() and G['good'][m].mean()>.95 and abs(np.median(G['fs'][m])-8)<4: return V
def stroke(n): y,x=np.indices((n,n)); a=n//2; return (np.abs((y-a)*.8+(x-a)*.6)<11)&(np.abs((x-a)*.8-(y-a)*.6)<n*.27)          # a slanting stroke 22 px wide
r=np.random.default_rng(4); P={}
L=json.load(open(f'{HERE}/../out/BARE92.json'))
for j in (14,36): P[f'0139 patch {j}']=(np.load(f'{HERE}/../big/P_{L[j][0]}_{int(L[j][1])+int(L[j][3])}_{int(L[j][2])+int(L[j][4])}_128.npz')['C'][6:23][:,8:168,8:168].copy(),None)
g=json.load(open(f'{HERE}/GREYS.json'))['greys'] if os.path.exists(f'{HERE}/GREYS.json') else {}
for n,p in (('0841','new0841a'),('0009B','new0009b')): P[n]=(bare(p,'b0',128,r),g.get(n))
for n,(V,gr) in P.items():
    J=stroke(V.shape[1]); t=time.time(); A,k=Q.lay(V,J,1.,np.random.default_rng(9),grey=gr,mid=7.5); t=time.time()-t; B,q=Q.lay(V,J,1.,np.random.default_rng(9),True,gr,7.5); C,_=Q.lay(V,J,1/3,np.random.default_rng(9),False,gr,7.5); A2,_=Q.lay(V,J,1.,np.random.default_rng(9),grey=gr,mid=7.5); Z,_=Q.lay(V,J,1.,np.random.default_rng(10),grey=gr,mid=7.5); d=lambda X:X.astype(float)-V; far=~ndi.binary_dilation(J,iterations=9)
    ok(f'{n}: the same lot gives the same ink, another lot another',(A==A2).all() and (A!=Z).any()); ok(f'{n}: ink and twin lie under the same plates, inside the outline ({k.sum()} of {J.sum()} px)',(k==q).all() and k[~J].sum()==0 and .15*J.sum()<k.sum()<.98*J.sum()); ok(f'{n}: nothing changes 9 px beside the outline',not (A!=V)[:,far].any() and not (B!=V)[:,far].any())
    a,b,c=d(A).sum(),d(B).sum(),d(C).sum(); ok(f'{n}: matter a px under plates {d(A)[:,k].sum(0).mean():+.1f} grey, whole sum of the twin {b/a:+.3f} of the ink\'s, a third of the strength {c/a:.2f}',abs(b/a)<.05 and .30<c/a<.37)
    f=Q.ground(V,gr,7.5)['fs']; u=np.round(f[None]-np.arange(17)[:,None,None]); m=np.array([d(A)[(u==h)&k[None]].mean() for h in range(-3,5)]); ok(f'{n}: the grey comes at the face: depth -3 to 4 px '+' '.join(f'{x:+.1f}' for x in m),2<=int(m.argmax())<=5); print(f'     {t:.1f} s a stroke')
for n,p in (('0841','new0841a'),('0009B','new0009b')):          # how often is the face known well enough, on places by lot?
    v=np.load(f'{AT}/{p}/v.npy',mmap_mode='r'); h=[]
    for i in r.permutation(len(v))[:24]:
        y,x=(int(q) for q in r.integers(0,1024-128,2)); V=np.asarray(v[i][:,y:y+128,x:x+128])
        if (V>0).mean()>.97: h.append([Q.slow(V.astype(np.float32),q)[1][stroke(128)].mean() for q in (7.5,9.5)])
    h=np.array(h).reshape(-1,2); print(f'     {n}: face known on over half of the outline at {(h[:,0]>.5).mean():.2f} (mid 7.5), {(h[:,1]>.5).mean():.2f} (mid 9.5) of {len(h)} places; over .8 at {(h[:,0]>.8).mean():.2f}, {(h[:,1]>.8).mean():.2f}',flush=True)
V=P['0139 patch 14'][0]; H=V.copy(); H[:,70:76]=0; W,k=Q.lay(H,stroke(160),1.,np.random.default_rng(9),mid=7.5); ok('empty px stay empty and carry no ink',(W[:,70:76]==0).all() and not k[70:76].any()); W,k=Q.lay(np.full((17,160,160),90,np.uint8),stroke(160),1.,np.random.default_rng(9)); ok('no face, nothing laid',(W==90).all() and not k.any()); print('ALL RIGHT' if not bad else f'{bad} WRONG')

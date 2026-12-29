"""dev_pix.py: DEVELOPMENT, pixel nets, maps already made for D1b's 133 windows: which partner and which weight, how large the noise, and how often a test on 70 windows would show the gain"""
import sys,json; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,bench as BE,patch as P,feats as FE; from scipy import ndimage as ndi
H=P.H; L=json.load(open(f'{H}/out/UP_LIST.json')); b0=np.load('DISK/Prizes/atra9/new139up/b0.npy',mmap_mode='r'); N=['real_1','real_2','real_3','real_4','realb_1','realb_2','realb_3','calc2_1','calc2_2','calc2_3','calc2_4']; M={n:np.load(f'{H}/big/N/up_{n}.npy') for n in N}; S={}; den=[];seg=[]
rk=lambda m:(m-np.median(m))/(np.percentile(m,84)-np.percentile(m,16)+1e-6); W_=(.25,.5,1.,2.)
def put(k,v): S.setdefault(k,[]).append(v)
for j,l in enumerate(L):
    z=np.load(f'{H}/big/U/{j}.npz'); ok=ndi.binary_erosion(np.pad(z['n']>.9,1,constant_values=True),iterations=1)[1:-1,1:-1]; I,J=FE.cells(np.asarray(b0[l[0]])); a,b=ok&(I>.6)&(I+J>.9),ok&(J>.9)&(I<.02)
    if a.sum()<4 or b.sum()<50: continue
    den.append(a.sum()); seg.append(l[1]); R={n:rk(M[n][j]) for n in N}; c4=rk(np.mean([R[f'calc2_{k}'] for k in (1,2,3,4)],0)); f=lambda m:BE.auc_w(m,a,b).sum()
    for s in (1,2,3,4):
        put(('alone',s),f(R[f'real_{s}'])); nx=s%4+1; put(('other real',s),f(R[f'real_{s}']+R[f'real_{nx}'])); put(('calc x1',s),f(R[f'real_{s}']+R[f'calc2_{s}']))
        if s<4: put(('second start',s),f(R[f'real_{s}']+R[f'realb_{s}']))
        for w in W_: put((f'4 calc nets, weight {w}',s),f(R[f'real_{s}']+w*c4))
    r4=rk(np.mean([R[f'real_{k}'] for k in (1,2,3,4)],0)); put(('4 real',0),f(r4)); [put((f'4 real + 4 calc, weight {w}',0),f(r4+w*c4)) for w in W_]; put(('4 calc',0),f(c4))
S={k:np.array(v) for k,v in S.items()}; den=np.array(den); seg=np.unique(seg,return_inverse=True)[1]; G=[np.flatnonzero(seg==u) for u in np.unique(seg)]; r=np.random.default_rng(0); n=len(den); I=[r.integers(0,n,n) for _ in range(2000)]; J=[np.concatenate([G[u] for u in r.integers(0,len(G),len(G))]) for _ in range(2000)]; g=lambda ks,i:np.mean([S[k][i].sum()/den[i].sum() for k in ks]); al=np.arange(n)
def line(nm,A,B): d=np.array([g(A,i)-g(B,i) for i in I]); e=np.array([g(A,i)-g(B,i) for i in J]); x=g(A,al)-g(B,al); print(f'{nm:52s} {g(A,al):.4f} - {g(B,al):.4f} = {x:+.4f} windows [{np.percentile(d,2.5):+.4f}, {np.percentile(d,97.5):+.4f}] windings [{np.percentile(e,2.5):+.4f}, {np.percentile(e,97.5):+.4f}]; error {d.std():.4f}, on 70 windows {d.std()*(n/70)**.5:.4f} -> shown in {np.mean(r.normal(x,d.std()*(n/70)**.5,20000)-1.96*d.std()*(n/70)**.5>0):.0%}')
K=lambda nm,ss=(1,2,3,4):[(nm,s) for s in ss]; line('second start less alone (lots 1-3)',K('second start',(1,2,3)),K('alone',(1,2,3))); line('other real lot less alone',K('other real'),K('alone')); line('one calculated net less alone',K('calc x1'),K('alone')); line('one calculated net less second start (lots 1-3)',K('calc x1',(1,2,3)),K('second start',(1,2,3)))
for w in W_: line(f'4 calculated nets, weight {w}, less alone',K(f'4 calc nets, weight {w}'),K('alone'))
line('4 calculated nets alone less real alone',[('4 calc',0)],K('alone')); [line(f'4 real + 4 calculated, weight {w}, less 4 real',[(f'4 real + 4 calc, weight {w}',0)],[('4 real',0)]) for w in W_]

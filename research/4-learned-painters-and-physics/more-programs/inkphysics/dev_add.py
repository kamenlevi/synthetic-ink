"""dev_add.py: DEVELOPMENT for the add-on test (labels of the open half and of D1b's windows only, all opened before). Net on the 42 numbers: what does calculated ink add beside n real inked cells, n = 500, 1,440 (as many as are known on PHerc 0211: .325 cm2), 5,414, all? Ways: maps added, or both in one lesson. Judge: the 133 windows of D1b. Lots of real windows by lot; every arm averaged over lots, windows drawn again for the errors."""
import sys,os,json,time; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,bench as BE,patch as P,feats as FE,numnet as NN; from scipy import ndimage as ndi
H=P.H; t0=time.time(); W=json.load(open(f'{H}/out/OPEN_WINDOWS.json')); D=BE.load('a',W,['m10b1']); sd=np.load(f'{H}/out/LOOK_a.npz')['sd']; bare=lambda d:d['ok']&(d['J']>.9)&(d['I']<.02); real=lambda d:d['ok']&(d['I']>.6)&(d['I']+d['J']>.9); made=lambda d,q:d['ok']&(d['full']>.9)&(d['M'][q]>.3*np.median(d['M'][q][d['full']>.9])); r3=np.random.default_rng(77)
for d in D:
    Z=BE.level(d['X'],d['ok'],sd); b=bare(d); d['B5']=NN.around(Z,d['ok'],b&(r3.random(b.shape)<.12)); d['A5']=NN.around(Z,d['ok'],real(d))
    if 'm10b1' in d['Y']: m=made(d,'m10b1'); d['P5']=NN.around(BE.level(d['Y']['m10b1'],d['ok'],sd),d['ok'],m); d['T5']=NN.around(Z,d['ok'],m)
U5=[d for d in D if len(d['A5'])>8 and len(d['B5'])>5]; HM=np.load(f'{H}/out/HOSTMEAN.npz'); P2=[];T2=[]
for f in sorted(os.listdir(f'{H}/big/HOST')):
    z=np.load(f'{H}/big/HOST/{f}')
    if 'bad' in z.files: continue
    mw=HM[str(int(z['win']))]; g=np.ones((11,11),bool); a=np.clip((z['X']-mw)/sd,-3,3)
    for v in range(3):
        fu=z[f'm{v}'].reshape(11,16,11,16).mean((1,3))>.9; fu[[0,-1]]=0; fu[:,[0,-1]]=0
        if fu.any(): P2.append(NN.around(np.clip((z[f'Y{v}']-mw)/sd,-3,3),g,fu)); T2.append(NN.around(a,g,fu))
P2,T2=np.concatenate(P2),np.concatenate(T2); tq=[d for d in D if 'P5' in d]; P1,T1=np.concatenate([d['P5'] for d in tq]),np.concatenate([d['T5'] for d in tq])
L=json.load(open(f'{H}/out/UP_LIST.json')); b0=np.load('DISK/Prizes/atra9/new139up/b0.npy',mmap_mode='r'); V=[]
for j,l in enumerate(L):          # labels of these 150 windows were opened for D1b
    z=np.load(f'{H}/big/U/{j}.npz'); ok=ndi.binary_erosion(np.pad(z['n']>.9,1,constant_values=True),iterations=1)[1:-1,1:-1]; I,J=FE.cells(np.asarray(b0[l[0]])); a,b=ok&(I>.6)&(I+J>.9),ok&(J>.9)&(I<.02)
    if a.sum()<4 or b.sum()<50: continue
    Z=BE.level(z['X'],ok,sd); V.append((NN.around(Z,ok,a),NN.around(Z,ok,b),l[1]))
print(len(U5),'real windows,',len(V),'judged windows; calculated pairs',len(P1),len(P2),f'{time.time()-t0:.0f}s',flush=True); den=np.array([len(v[0]) for v in V]); seg=np.unique([v[2] for v in V],return_inverse=True)[1]; G=[np.flatnonzero(seg==u) for u in np.unique(seg)]
def out(n): return [(NN.say(n,a),NN.say(n,b)) for a,b,_ in V]
def nrm(o): r=[]; [r.append(((a-np.median(b))/(b.std()+1e-6),(b-np.median(b))/(b.std()+1e-6))) for a,b in o]; return r
def add(*os_): return [tuple(sum(x[k] for x in q) for k in (0,1)) for q in zip(*[nrm(o) for o in os_])]
def score(o): r=[]; [r.append(((np.searchsorted(np.sort(b),a,'left')+np.searchsorted(np.sort(b),a,'right'))/2/len(b)).sum()) for a,b in o]; return np.array(r)
def lot(n,s):
    if n is None: k=U5
    else:
        c=0;k=[]
        for j in np.random.default_rng(1000+s).permutation(len(U5)):
            if len(U5[j]['A5'])>n*.6 and n<2000: continue          # no single window may fill a small lot
            k.append(U5[j]); c+=len(U5[j]['A5'])
            if c>=n: break
    return np.concatenate([d['A5'] for d in k]),np.concatenate([d['B5'] for d in k]),len(k)
def even(P,Q,p,q,seed):
    """both lessons with the same weight: the smaller one is drawn again up to the larger"""
    r=np.random.default_rng(seed); n=max(len(P),len(p)); f=lambda x:x[r.permutation(len(x))] if len(x)==n else x[r.integers(0,len(x),n)]; i=r.integers(0,len(p),n) if len(p)<n else r.permutation(len(p)); return np.concatenate([f(P),p[i]]),np.concatenate([Q[r.integers(0,len(Q),n)],q[i]])
C2=[out(NN.teach(P2,T2,50+s)) for s in range(8)]; C1=[out(NN.teach(P1,T1,50+s)) for s in range(8)]; R={}
S=int(sys.argv[1]) if len(sys.argv)>1 else 8
for n in (500,1440,5414,None):
    A={}; nl=S if n else 3
    for s in range(nl):
        a,b,k=lot(n,s); ep=6 if n is None else 12 if n>2000 else 24; o=out(NN.teach(a,b,s,ep=ep)); o2=out(NN.teach(a,b,100+s,ep=ep)); a_,b_,_=lot(n,s+50) if n else (a,b,0); p_,q_=even(a,b,P2,T2,s); m2=out(NN.teach(p_,q_,s,ep=6 if n is None else 12)); p_,q_=even(a,b,P1,T1,s); m1=out(NN.teach(p_,q_,s,ep=6 if n is None else 12))
        for nm,x in (('real alone',o),('real + second start',add(o,o2)),('real + other real lot',add(o,out(NN.teach(a_,b_,s,ep=ep))) if n else None),('real + calc 2, maps',add(o,C2[s])),('real + calc 1, maps',add(o,C1[s])),('one lesson, calc 2',m2),('one lesson, calc 1',m1),('calc 2 alone',C2[s]),('calc 1 alone',C1[s])):
            if x is not None: A.setdefault(nm,[]).append(score(x))
    R[n]={q:np.array(v) for q,v in A.items()}; r=np.random.default_rng(0); I=[r.integers(0,len(V),len(V)) for _ in range(2000)]; J=[np.concatenate([G[u] for u in r.integers(0,len(G),len(G))]) for _ in range(2000)]; f=lambda q,i:R[n][q][:,i].sum()/den[i].sum()/len(R[n][q]); al=np.arange(len(V)); print(f'\nbeside {n or "ALL"} real cells ({nl} lots, last one {k} windows) {time.time()-t0:.0f}s')
    for q in R[n]:
        d=np.array([f(q,i)-f('real + second start',i) for i in I]); e=np.array([f(q,i)-f('real + second start',i) for i in J]); print(f'  {q:24s} {f(q,al):.4f}  less "second start" {f(q,al)-f("real + second start",al):+.4f}  windows [{np.percentile(d,2.5):+.4f}, {np.percentile(d,97.5):+.4f}] windings [{np.percentile(e,2.5):+.4f}, {np.percentile(e,97.5):+.4f}]  spread of lots {np.std(R[n][q].sum(1)/den.sum()):.4f}',flush=True)
np.savez(f'{H}/out/DEV_ADD.npz',den=den,seg=seg,**{f'{n}__{q}'.replace(' ','_').replace(',',''):v for n in R for q,v in R[n].items()})

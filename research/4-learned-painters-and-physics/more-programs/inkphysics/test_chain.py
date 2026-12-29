"""test_chain.py make|clean: made-up answers of a good case in the card's own file form for ALL lists (1, 4, 5, 6, 7), tag fakeZ, so that judge5.py 0139, judge5.py P4 and countNN_e9.py dry run from file to word as they will on epoch 9. True noise = the old net's inner numbers on bare papyrus; planted mark .6 shared by the four inks."""
import numpy as np,sys,glob,os; H='LABS/inkphysics'; C=f'{H}/big/CARD'
if sys.argv[1]=='clean': [os.remove(f) for f in glob.glob(f'{C}/OUT*fakeZ_*.npz')+glob.glob(f'{H}/out/JUDGE5_*fakeZ.json')]; sys.exit()
q=lambda f:int(f.split('_')[-1][:-4]); z=np.load(f'{C}/IN.npz'); name=z['name']; T=np.concatenate([np.load(f)['rows'][np.isin(name[q(f)*100:q(f)*100+100],('twin','mbare'))] for f in sorted(glob.glob(f'{C}/OUT_[0-9]*.npz'),key=q)]).astype(np.float32); r=np.random.default_rng(8); sd=T.std((0,1))+1e-6; d=lambda:(lambda e:e/np.sqrt((e**2).mean()))(r.standard_normal(1360).astype(np.float32)); u=d(); err={}; net=.55*u+.84*d(); a=.035; INK=('film','smooth','light','thick','thin','str','nf','mr7','mr8'); lo=lambda Q:((Q/sd)@(net/1360)*20).astype(np.float32)
mark=lambda nm:u if nm in ('real','turn') or nm[:3]=='202' else .6*u+.8*err.setdefault('film' if nm=='thin' else nm,d()) if nm in INK else err.setdefault(nm,d())
A={}
def keep(l,R): A.setdefault(l,[]).append((R.astype(np.float16),lo(R)))
def put(l,n,kind,grp,nm,cel,base=None):
    B={}
    for s in range(0,n,100):
        R=np.empty((min(100,n-s),36,1360),np.float32)
        for k in range(len(R)):
            i=s+k; key=(str(kind[i]),int(grp[i]),l if base is None else base) if str(kind[i])!='real' else ('r',i,l); b=B.setdefault(key,T[r.integers(len(T))]) if key[0]!='r' else T[r.integers(len(T))]; R[k]=b; on=cel[i]==1
            if nm[i] not in ('twin','mbare','skintwin','barecol'): R[k][on]+=a*mark(str(nm[i]))*sd
        keep(l,R)
    return B
B1=put('',len(name),z['kind'],z['grp'],name,z['cells']); z4=np.load(f'{C}/IN4.npz'); B4=put('4',len(z4['name']),z4['kind'],z4['grp'],z4['name'],z4['cells']); z5=np.load(f'{C}/IN5.npz'); n=len(z5['name'])
for s in range(0,n,100):
    R=np.empty((min(100,n-s),36,1360),np.float32)
    for k in range(len(R)): i=s+k; p=z5['sc'][i]=='P4'; R[k]=(B4 if p else B1)['made',int(z5['grp'][i]),'4' if p else '']; R[k][z5['cells'][i]==1]+=a*mark(str(z5['name'][i]))*sd
    keep('5',R)
z7=np.load(f'{C}/IN7.npz'); n6=len(np.load(f'{C}/IN6.npz')['win']); lab=np.random.default_rng(1).random((n6,36))<.12
for l,c in (('7',z7['cells']==1),('6',lab)):
    for s in range(0,len(c),100): R=T[r.integers(0,len(T),min(100,len(c)-s))].copy(); R[c[s:s+100]]+=a*u*sd; keep(l,R)
sys.path.insert(0,f'{H}/code'); import need9; A={l:[np.concatenate(q) for q in zip(*v)] for l,v in A.items()}; K={}
for l,idx,nm in [*need9.order(),('6',np.arange(n6),'sealed')]:
    for s in range(0,len(idx),100): j=idx[s:s+100]; k=K[l]=K.get(l,-1)+1; np.savez(f'{C}/OUT{l}fakeZ_{k}.npz',rows=A[l][0][j],logit=A[l][1][j],i=j)
print('made-up answers written',{l:len(glob.glob(f'{C}/OUT{l}fakeZ_*.npz')) for l in ('','4','5','6','7')})

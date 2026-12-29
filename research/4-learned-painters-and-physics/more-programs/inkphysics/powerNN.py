""""""
import json,time,sys; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,rd,feats as FE
H='LABS/inkphysics'; U=json.load(open(f'{H}/out/UP_LIST.json')); shut={q[0] for q in json.load(open(f'{H}/out/LISTNN.json'))}; r=np.random.default_rng(NN); t=time.time(); A=[];n9=0
for j in r.permutation(len(U))[:NN]:
    assert U[j][0] not in shut; I,J=FE.cells(rd.win('DISK/Prizes/atra9/new139up/b0.npy',U[j][0])); n=np.load(f'{H}/big/U/{j}.npz')['n']>.9; got=[]; a=b=0
    for y,x in r.permutation([(i,k) for i in range(57) for k in range(57)]):
        if len(got)==8: break
        if n[y+1:y+7,x+1:x+7].sum()<32 or any(max(abs(y-p),abs(x-q))<6 for p,q in got): continue
        got.append((y,x)); s=np.s_[y+1:y+7,x+1:x+7]; a+=int(((I[s]>.6)&(I[s]+J[s]>.9)&n[s]).sum()); b+=int(((J[s]>.9)&(I[s]<.02)&n[s]).sum())
    A.append((a,b,U[j][2])); n9+=len(got)
A=np.array(A); k=(A[:,0]>0)&(A[:,1]>=3); print(f'{n9} crops on {len(A)} open windows: {int(A[:,0].sum())} inked cells, {int(A[:,1].sum())} bare; windows that count {int(k.sum())}, inked cells on them {int(A[k,0].sum())}, windings {len(np.unique(A[k,2]))}; {time.time()-t:.0f}s')

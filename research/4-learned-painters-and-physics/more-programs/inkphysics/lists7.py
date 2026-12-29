""""""
import json,time,sys,os; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,rd,feats as FE
H='LABS/inkphysics'; U=json.load(open(f'{H}/out/UP_LIST.json')); shut={q[0] for q in json.load(open(f'{H}/out/LISTNN.json'))}; r=np.random.default_rng(NN); t=time.time(); X=[];K=[];C=[]
for j in r.permutation(len(U))[:NN]:
    assert U[j][0] not in shut; I,J=FE.cells(rd.win('DISK/Prizes/atra9/new139up/b0.npy',U[j][0])); n=np.load(f'{H}/big/U/{j}.npz')['n']>.9; got=[]; V=None
    for y,x in r.permutation([(i,k) for i in range(57) for k in range(57)]):
        if len(got)==8: break
        if n[y+1:y+7,x+1:x+7].sum()<32 or any(max(abs(y-p),abs(x-q))<6 for p,q in got): continue
        got.append((y,x)); s=np.s_[y+1:y+7,x+1:x+7]; V=rd.win('DISK/Prizes/atra9/new139up/v.npy',U[j][0]) if V is None else V; X.append(V[:16,y*16:y*16+128,x*16:x*16+128].copy()); K.append((j,y,x,U[j][2])); C.append(np.where((I[s]>.6)&(I[s]+J[s]>.9)&n[s],1,np.where((J[s]>.9)&(I[s]<.02)&n[s],2,0)).ravel())
K=np.array(K); C=np.array(C,np.uint8); np.savez(f'{H}/big/CARD/IN7.npz',v=np.array(X,np.uint8),win=K[:,0],y=K[:,1],x=K[:,2],wind=K[:,3],cells=C); print('IN7',len(X),'crops,',int((C==1).sum()),'inked,',int((C==2).sum()),'bare cells, windings',np.unique(K[:,3]).tolist(),f'{time.time()-t:.0f}s')
z=np.load(f'{H}/big/CARD/IN6.npz'); z={k:z[k] for k in z.files}
if len(z['v'])==1375: f=f'{H}/big/CARD/IN6.npz'; np.savez(f+'.tmp.npz',**{k:a[:1052] for k,a in z.items()}); os.replace(f+'.tmp.npz',f); print('IN6 cut to its first two lots, 1052')

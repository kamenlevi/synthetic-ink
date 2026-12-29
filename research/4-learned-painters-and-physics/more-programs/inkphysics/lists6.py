""""""
import json,time; import numpy as np
H='LABS/inkphysics'; t=time.time(); A=np.load(f'{H}/big/CARD/sNN.npy',mmap_mode='r'); L=json.load(open(f'{H}/out/LISTNN.json')); r=np.random.default_rng(NN); X=[];K=[];GOT={}
for k in range(len(L)):
    n=np.load(f'{H}/big/UNN/{k}.npz')['n']>.9; V=None; got=[]
    for y,x in r.permutation([(i,j) for i in range(0,57) for j in range(0,57)]):
        if len(got)==8: break
        if n[y+1:y+7,x+1:x+7].sum()<32 or any(max(abs(y-a),abs(x-b))<6 for a,b in got): continue
        V=np.array(A[k]) if V is None else V; X.append(V[:16,y*16:y*16+128,x*16:x*16+128].copy()); K.append((k,y,x,L[k][2])); got.append((y,x))
    GOT[k]=got
for lot in (2,3):
    r=np.random.default_rng([NN,lot])
    for k in range(len(L)):
        n=np.load(f'{H}/big/UNN/{k}.npz')['n']>.9; V=None; m=0
        for y,x in r.permutation([(i,j) for i in range(0,57) for j in range(0,57)]):
            if m==8: break
            if n[y+1:y+7,x+1:x+7].sum()<32 or any(max(abs(y-a),abs(x-b))<6 for a,b in GOT[k]): continue
            V=np.array(A[k]) if V is None else V; X.append(V[:16,y*16:y*16+128,x*16:x*16+128].copy()); K.append((k,y,x,L[k][2])); GOT[k].append((y,x)); m+=1
    print('after lot',lot,len(X),flush=True)
K=np.array(K); np.savez(f'{H}/big/CARD/IN6.npz',v=np.array(X,np.uint8),win=K[:,0],y=K[:,1],x=K[:,2],wind=K[:,3]); print('IN6',len(X),'crops on',len(np.unique(K[:,0])),'windows, windings',np.unique(K[:,3]).tolist(),f'{time.time()-t:.0f}s')

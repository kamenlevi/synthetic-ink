"""feat_up.py: 42 numbers a cell for windows of the pack new139up that lie on OPEN segments of PHerc 0139 and share under a tenth of their area with any window of y139a to d. Reads v.npy and names only: no label file is opened here."""
import sys,os,json,time; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import numpy as np,feats as FE,pub
H=pub.H; A='DISK/Prizes/atra9/new139up'; L=[q for q in json.load(open(f'{H}/out/UP_PLACES.json'))['open'] if q[5]<.1]; L.sort(); json.dump(L,open(f'{H}/out/UP_LIST.json','w')); v=np.load(f'{A}/v.npy',mmap_mode='r'); os.makedirs(f'{H}/big/U',exist_ok=True); t=time.time(); k,n=int(sys.argv[1]),int(sys.argv[2])
for j in range(k,len(L),n):
    f=f'{H}/big/U/{j}.npz'
    if os.path.exists(f): continue
    V=np.asarray(v[L[j][0]]); X,nn=FE.raw(V); np.savez(f,X=X.astype(np.float32),n=nn.astype(np.float32))
    if j%30<n: print(j,'of',len(L),f'{time.time()-t:.0f}s',flush=True)
print('DONE',k,len(L),'windows')

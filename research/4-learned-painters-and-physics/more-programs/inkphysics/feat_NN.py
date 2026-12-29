"""feat_NN.py K N: the 42 numbers of the NN shut windows, from the copied scan layers (big/XNN.npy); no label file is opened -> big/UNN/<j>.npz"""
import sys,os; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,feats as FE,pub
H=pub.H; v=np.load(f'{H}/big/XNN.npy',mmap_mode='r'); os.makedirs(f'{H}/big/UNN',exist_ok=True); k,n=int(sys.argv[1]),int(sys.argv[2])
for j in range(k,len(v),n):
    f=f'{H}/big/UNN/{j}.npz'
    if not os.path.exists(f): X,nn=FE.raw(np.asarray(v[j])); np.savez(f,X=X.astype(np.float32),n=nn.astype(np.float32))

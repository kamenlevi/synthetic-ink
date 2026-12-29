"""train_one.py NAME LESSON SEED pairs|single [flip]: one small pixel net, taught as in the test page (8 rounds). flip = every stack upside down (ink on the other face)"""
import sys,os; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,torch,net as NN,patch as P
name,les,seed,kind=sys.argv[1],sys.argv[2],int(sys.argv[3]),sys.argv[4]; f=f'{P.H}/big/N/net_{name}.pt'
if not os.path.exists(f):
    X=np.load(f'{P.H}/big/N/{les}_x.npy',mmap_mode='r'); z=np.load(f'{P.H}/big/N/{les}_y.npz')
    class Flip:
        def __len__(s): return len(X)
        def __getitem__(s,i): return X[i][:,::-1].copy()
    n=NN.train(Flip() if 'flip' in sys.argv else X,z['Y'],z['M'],seed=seed,epochs=8,pairs=kind=='pairs',log=name); torch.save(n.state_dict(),f)

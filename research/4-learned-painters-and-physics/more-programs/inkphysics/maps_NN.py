"""maps_NN.py NET ..: pixel nets read the NN shut windows (scan only) -> big/N/sNN_<net>.npy"""
import sys,os; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,torch,net as NN,pub; torch.set_num_threads(1)
H=pub.H; v=np.load(f'{H}/big/XNN.npy',mmap_mode='r')
for name in sys.argv[1:]:
    f=f'{H}/big/N/sNN_{name}.npy'
    if not os.path.exists(f): n=NN.Net(); n.load_state_dict(torch.load(f'{H}/big/N/net_{name}.pt')); n.eval(); np.save(f,np.stack([NN.read(n,np.asarray(x)) for x in v]))

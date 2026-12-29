"""up_maps.py NET ..: small pixel nets read the windows of out/UP_LIST.json (scan only, no label file) -> big/N/up_<net>.npy"""
import sys,os,json,time; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,torch,net as NN,pub; torch.set_num_threads(1)
H=pub.H; L=json.load(open(f'{H}/out/UP_LIST.json')); v=np.load('DISK/Prizes/atra9/new139up/v.npy',mmap_mode='r'); t=time.time()
for name in sys.argv[1:]:
    f=f'{H}/big/N/up_{name}.npy'
    if os.path.exists(f): continue
    n=NN.Net(); n.load_state_dict(torch.load(f'{H}/big/N/net_{name}.pt')); n.eval(); np.save(f,np.stack([NN.read(n,np.asarray(v[l[0]])) for l in L])); print(name,'READ',len(L),f'{time.time()-t:.0f}s',flush=True)

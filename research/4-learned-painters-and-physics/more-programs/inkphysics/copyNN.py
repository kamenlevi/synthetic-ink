""""""
import json,os,numpy as np
H='LABS/inkphysics'; L=json.load(open(f'{H}/out/LISTNN.json')); v=np.load('DISK/Prizes/atra9/new139up/v.npy',mmap_mode='r'); X=np.lib.format.open_memmap(f'{H}/big/XNN.npy','w+',np.uint8,(NN,17,1024,1024))
for j,l in enumerate(L): X[j]=v[l[0]]
X.flush(); os.path.exists(f'{H}/big/CARD/sNN.npy') or os.link(f'{H}/big/XNN.npy',f'{H}/big/CARD/sNN.npy'); print('DONE')

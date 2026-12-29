""""""
import os,json,sys; src=open('LABS/inkphysics/code/net_open.py').read().split("for name in sys.argv[1:]:")[0]; exec(src); os.makedirs(f'{H}/big/CARD',exist_ok=True)
f=f'{H}/big/CARD/open.npy'
if not os.path.exists(f): o=np.stack([np.asarray(v[W[i][5]][W[i][6]]) for i in idx]); np.save(f,o); json.dump(idx,open(f'{H}/big/CARD/open.json','w')); print('open',o.shape)
f=f'{H}/big/CARD/up.npy'
if not os.path.exists(f): L=json.load(open(f'{H}/out/UP_LIST.json')); u=np.load('DISK/Prizes/atra9/new139up/v.npy',mmap_mode='r'); o=np.stack([np.asarray(u[l[0]]) for l in L]); np.save(f,o); print('up',o.shape)
if not os.path.exists(f'{H}/big/CARD/sNN.npy'): os.link(f'{H}/big/XNN.npy',f'{H}/big/CARD/sNN.npy'); print('sNN linked')

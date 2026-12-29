"""net_open.py NET ..: small pixel nets on REAL ink of the open half (60 windows with ink, none of them in the lots the real nets learned from); stored maps -> big/N/open_<net>.npy; then the count"""
import sys,os,json; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,torch,net as NN,patch as P,bench as BE; from scipy import ndimage as ndi
H=P.H; W=json.load(open(f'{H}/out/OPEN_WINDOWS.json')); v={p:np.load(f'{P.A}/y139{p}/v.npy',mmap_mode='r') for p in 'abcd'}; L=[int(f[:-4]) for f in os.listdir(f'{H}/big/L_a')]; L.sort(); want=5713; used=set(); hostw={(l[5],l[6]) for l in json.load(open(f'{H}/out/BARE92.json'))}
for seed in (1,2):          # the lots of net_lesson.py real, drawn again
    rng=np.random.default_rng([seed,3]); k=0
    for i in rng.permutation(L):
        z=np.load(f'{H}/big/L_a/{i}.npz'); a=((z['I']>.6)&(z['I']+z['J']>.9)&(z['n']>.9)).sum()
        if a<10 and k+a<want*.98: continue
        used.add(int(i)); k+=a
        if k>=want: break
Z={}
for i in L:
    z=np.load(f'{H}/big/L_a/{i}.npz'); ok=ndi.binary_erosion(np.pad(z['n']>.9,1,constant_values=True))[1:-1,1:-1]; a=ok&(z['I']>.6)&(z['I']+z['J']>.9); b=ok&(z['J']>.9)&(z['I']<.02)
    if i not in used and a.sum()>=30 and b.sum()>=100 and (W[i][5],W[i][6]) not in hostw: Z[i]=(a,b)
idx=sorted(np.random.default_rng(6).permutation(sorted(Z))[:60].tolist()); print(len(Z),'windows free of any lesson, read',len(idx)); R={}
for name in sys.argv[1:]:
    f=f'{H}/big/N/open_{name}.npy'
    if not os.path.exists(f): n=NN.Net(); n.load_state_dict(torch.load(f'{H}/big/N/net_{name}.pt')); n.eval(); np.save(f,np.stack([NN.read(n,np.asarray(v[W[i][5]][W[i][6]])) for i in idx]))
    M=np.load(f); R[name]=np.array([[BE.auc_w(m,*Z[i]).sum(),Z[i][0].sum()] for m,i in zip(M,idx)])
B={k:BE.boot(q[:,0],q[:,1]) for k,q in R.items()}; [print(f'{k:16s} {b[0]:.4f} [{b[1]:.4f}, {b[2]:.4f}]') for k,b in B.items()]

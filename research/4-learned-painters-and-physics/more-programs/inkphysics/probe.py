"""probe.py: small pixel nets taught on REAL ink as a fast probe: how strongly do they answer to made strokes (log odds inside the stroke, made less the untouched twin), by recipe and strength? For scale: the same nets' answer to real ink over bare papyrus of the same open window."""
import sys,os,json; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,torch,net as NN,patch as P; torch.set_num_threads(1); H=P.H
NET=[]
for s in (1,2,3,4): n=NN.Net(); n.load_state_dict(torch.load(f'{H}/big/N/net_real_{s}.pt')); n.eval(); NET.append(n)
OFF=[(a,b) for a in (0,16,32,48) for b in (0,16,32,48)]
def ask(V,nets=NET):
    """V [17,176,176] -> [nets, 11, 11] cells, mean over the 16 crops that hold a cell in their inner part"""
    X=NN.norm(torch.from_numpy(np.stack([V[:,a:a+128,b:b+128] for a,b in OFF]).astype(np.float32))); o=np.zeros((len(nets),11,11)); k=np.zeros((11,11))
    with torch.inference_mode(): Z=[n(X).numpy() for n in nets]
    for i,(a,b) in enumerate(OFF):
        s=np.s_[a//16+1:a//16+7,b//16+1:b//16+7]; k[s]+=1
        for q,z in enumerate(Z): o[(q,)+s]+=z[i,1:7,1:7]
    return o/np.maximum(k,1)
if __name__=='__main__':
    for s in ('HOST','HOST3'):
        R=[]
        for f in sorted(os.listdir(f'{H}/big/{s}')):
            z=np.load(f'{H}/big/{s}/{f}')
            if 'bad' in z.files: continue
            c=ask(z['C'])
            for v in range(3):
                fu=z[f'm{v}'].reshape(11,16,11,16).mean((1,3))>.9; fu[[0,-1]]=0; fu[:,[0,-1]]=0
                if fu.sum()<3: continue
                R.append((float(z[f'share{v}']),*(ask(z[f'V{v}'])-c)[:,fu].mean(1)))
        R=np.array(R); print(s,len(R),'strokes')
        for a,b in ((.1,.2),(.2,.3),(.3,.45),(.45,.7),(.7,1.01)):
            k=(R[:,0]>=a)&(R[:,0]<b)
            if k.sum(): print(f'   strength {a}-{b}: {k.sum():3d} strokes, answer by net {R[k,1:].mean(0).round(2).tolist()} mean {R[k,1:].mean():+.2f}')
    Z={}; src=open(f'{H}/code/net_open.py').read().split("for name in sys.argv[1:]:")[0]; exec(src)
    for s in (1,2):
        M=np.load(f'{H}/big/N/open_real_{s}.npy'); d=[m[Z[i][0]].mean()-m[Z[i][1]].mean() for m,i in zip(M,idx)]; print(f'real_{s}: REAL ink less bare, {len(d)} open windows: {np.mean(d):+.2f} (spread {np.std(d):.2f})')

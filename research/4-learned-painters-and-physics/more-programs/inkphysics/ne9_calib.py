"""ne9_calib.py: how large the numbers inside EPOCH 9 get, for its 16 bit build on the Neural Engine (after lab ane's calib_s.py and scales.py): for each of the 69 norms the usual 1 / spread of its groups, median over 14 windows of 64 px, bare twins and real crops of 0139 and Paris 4 (no label looked at) -> big/NE9/scales.npz"""
import sys,time,math; sys.path[:0]=['LABS/checks/work/runon/studio']; import numpy as np,torch,studio as S; torch.set_num_threads(3)
C='LABS/inkphysics/big'; S.WEIGHTS=f'{C}/CARD/epoch9.safetensors'; W=S.weights('cpu',torch.float32); name={id(v):k for k,v in W.items()}; R={}; gn0=S.gn; t=time.time()
def gn(x,w,b):
    B,D,Q,H,X=x.shape; g=math.gcd(32,Q); y=x.reshape(B,D,g,-1); m=y.mean((1,3),keepdim=True); d=y-m; R.setdefault(name[id(w)],[]).append(torch.stack([d.pow(2).mean((1,3))[0].sqrt(),d.abs().amax((1,3))[0]]).numpy()); return gn0(x,w,b)
S.gn=gn; r=np.random.default_rng(9); n=0
for f,k in (('IN',9),('IN4',5)):
    z=np.load(f'{C}/CARD/{f}.npz'); V=z['v']
    for i in r.choice(np.flatnonzero(np.isin(z['name'],('twin',))|(z['kind']=='real')),k,False):
        y,x=r.integers(0,65,2); q=torch.from_numpy(V[i,:16,y:y+64,x:x+64].copy())[None].float().clamp_(0,200).div_(255)
        with torch.inference_mode(): S.net(q,W)
        n+=1; print(n,f,f'{time.time()-t:.0f}s',flush=True)
    del V
o={k[:-7]:1/np.median([a[0] for a in v],0) for k,v in R.items()}; assert len(o)==69 and all(np.isfinite(v).all() for v in o.values()); np.savez(f'{C}/NE9/scales.npz',**o); q=np.load('DISK/Prizes/ane/w/scales.npz'); rr=np.concatenate([np.log2(o[k]/q[k]) for k in o]); print(f'69 norms; farthest px after scaling {max(float((a[1]*o[k[:-7]]).max()) for k,v in R.items() for a in v):.0f} (over 255 leaves 16 bit); against the old net a scale differs by a factor of {2**np.abs(rr).max():.1f} at most, {2**np.median(np.abs(rr)):.2f} in the middle  {time.time()-t:.0f}s')

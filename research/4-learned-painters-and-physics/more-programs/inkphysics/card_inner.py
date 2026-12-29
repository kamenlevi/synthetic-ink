"""card_inner.py cpu|mps [N]: the winner's net over big/CARD/IN.npz with lab copy's inner.py: a row of 1,360 inner numbers and the log odds for every cell of 16 px (6 x 6 a window). Two releases of the same net, if both are there: e9 = epoch 9 (learned only 0814, 0841, 0009B; big/CARD/epoch9.safetensors) first, then soft = softloss (learned 0139 too). Goes on where it stopped; stops by itself after LIMIT s. mps only inside the card's queue. -> big/CARD/OUT_<k>.npz (soft), OUTe9_<k>.npz: pieces of 100 windows"""
import sys,os,time; sys.path[:0]=['LABS/copy','LABS/checks/work/runon/studio']; import numpy as np,torch,studio,inner
H='LABS/inkphysics'; dev=sys.argv[1]; z=np.load(f'{H}/big/CARD/IN.npz'); v=z['v']; N=int(sys.argv[2]) if len(sys.argv)>2 else len(v); LIMIT=float(os.environ.get('LIMIT','420')); T=time.time(); SOFT=studio.WEIGHTS; E9=f'{H}/big/CARD/epoch9.safetensors'; cp='' if dev=='mps' else 'cpu'
for tag,wf in (('e9',E9),('',SOFT)):
    if not os.path.exists(wf) or all(os.path.exists(f'{H}/big/CARD/OUT{cp}{tag}_{a//100}.npz') for a in range(0,N,100)): continue
    if time.time()-T>LIMIT: break
    up,gn=getattr(studio,'up0',studio.up),getattr(studio,'gn0',studio.gn); studio.up0,studio.gn0=up,gn; studio.up,studio.gn=up,gn; studio.KERNEL.clear(); studio.WEIGHTS=wf; I=inner.Inner(dev); c0=inner.control(I) if dev=='mps' and not tag else 0.; assert c0<.01
    for a in range(0,N,100):
        f=f'{H}/big/CARD/OUT{cp}{tag}_{a//100}.npz'
        if os.path.exists(f): continue
        if time.time()-T>LIMIT: print('STOPPED BY THE CLOCK at',tag,a); break
        R=[];L=[]
        for i in range(a,min(a+100,N),2):
            p,q=I(v[i:min(i+2,N)]); b=len(p); p=np.clip(p,1e-5,1-1e-5); L.append(np.log(p/(1-p)).reshape(b,6,16,6,16).mean((2,4)).reshape(b,36)); R.append(q.reshape(b,6,4,6,4,1360).mean((2,4)).reshape(b,36,1360).astype(np.float16))
        np.savez(f+'.tmp.npz',rows=np.concatenate(R),logit=np.concatenate(L)); os.replace(f+'.tmp.npz',f); print(tag or 'soft',a,'to',i+b,f'{time.time()-T:.0f}s',flush=True)
    print(tag or 'soft','done, control',c0,f'{time.time()-T:.0f}s',flush=True); del I
    if dev=='mps': torch.mps.empty_cache()

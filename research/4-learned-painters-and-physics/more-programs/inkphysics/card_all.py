"""card_all.py mps|cpu [NA NB]: ONE turn of the card, everything in order of worth, stopped by its own clock (LIMIT s), going on where it stopped. Lists: A = big/CARD/IN.npz (answer and the 1,360 inner numbers a cell of 16 px), B = big/CARD/IN2.npz (answer only: the take-away arms, plain looks). Releases of the winner's net: e9 = epoch 9, which never saw 0139 (big/CARD/epoch9.safetensors, if it is there) goes first with both lists, then soft = softloss. -> big/CARD/OUT<cpu><tag>_<k>.npz (A: rows, logit), OUT2<cpu><tag>_<k>.npz (B: logit); logit = mean log odds a cell, [n, 36]; pieces of 100 windows. mps only inside the card's queue."""
import sys,os,time; sys.path[:0]=['LABS/copy','LABS/checks/work/runon/studio']; import numpy as np,torch,studio,inner
H='LABS/inkphysics'; dev=sys.argv[1]; NA,NB=(int(sys.argv[2]),int(sys.argv[3])) if len(sys.argv)>3 else (10**9,10**9); LIMIT=float(os.environ.get('LIMIT','1080')); T=time.time(); cp='' if dev=='mps' else 'cpu'; SOFT=studio.WEIGHTS; E9=f'{H}/big/CARD/epoch9.safetensors'; up0,gn0=studio.up,studio.gn; A=np.load(f'{H}/big/CARD/IN.npz')['v'][:NA]; B=np.load(f'{H}/big/CARD/IN2.npz')['v'][:NB]; cell=lambda p:(lambda q:np.log(q/(1-q)).reshape(len(q),6,16,6,16).mean((2,4)).reshape(len(q),36))(np.clip(p,1e-5,1-1e-5)); out=False
for tag,wf in (('e9',E9),('',SOFT)):
    if not os.path.exists(wf) or out: continue
    F=lambda l,k:f'{H}/big/CARD/OUT{l}{cp}{tag}_{k}.npz'
    if all(os.path.exists(F('',a//100)) for a in range(0,len(A),100)) and all(os.path.exists(F('2',a//100)) for a in range(0,len(B),100)): continue
    studio.up,studio.gn=up0,gn0; studio.KERNEL.clear(); studio.WEIGHTS=wf; I=inner.Inner(dev); c=inner.control(I) if dev=='mps' and not tag else 0.; assert c<.01,'the control windows moved'; print(tag or 'soft',f'loaded, control {c:.4f}  {time.time()-T:.0f}s',flush=True)
    for l,V,bs in (('',A,2),('2',B,4)):
        t=time.time(); n0=0
        for a in range(0,len(V),100):
            f=F(l,a//100)
            if os.path.exists(f): continue
            if time.time()-T>LIMIT: print('STOPPED BY THE CLOCK at',tag or 'soft','list',l or '1',a,flush=True); out=True; break
            L=[];R=[]
            for i in range(a,min(a+100,len(V)),bs):
                p,q=I(V[i:min(i+bs,a+100,len(V))],l==''); L.append(cell(p)); n0+=len(p)
                if q is not None: R.append(q.reshape(len(p),6,4,6,4,1360).mean((2,4)).reshape(len(p),36,1360).astype(np.float16))
            d=dict(logit=np.concatenate(L)); d.update(rows=np.concatenate(R)) if R else None; np.savez(f+'.tmp.npz',**d); os.replace(f+'.tmp.npz',f)
        if n0: print(tag or 'soft','list',l or '1',n0,'windows',f'{(time.time()-t)/n0:.2f} s each, clock {time.time()-T:.0f}s',flush=True)
        if out: break
    del I
    if dev=='mps': torch.mps.empty_cache()
print('DONE' if not out else 'NOT ALL READ',f'{time.time()-T:.0f}s')

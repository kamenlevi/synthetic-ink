"""card_e9.py mps|cpu [N]: ONE turn of the card for EPOCH 9, the best net's first version, which has learned only 0814, 0841, 0009B: PHerc 0139 and Paris 4 are strangers to it, as 0211 is. In order of worth, stopped by its own clock (LIMIT s), going on where it stopped:
 1 IN.npz   0139: real ink, made ink of all kinds, noughts (answer + 1,360 inner numbers)   -> OUTe9_<k>.npz
 2 IN4.npz  Paris 4: real ink in both layer orders, made ink of both kinds, noughts (same)   -> OUT4e9_<k>.npz
 5 IN5.npz  if there: more places with made ink on 0139 and Paris 4 (same)                   -> OUT5e9_<k>.npz
 3 IN3.npz  0139: lab faint's crops, answer only, to add small nets (add_best.py e9)          -> OUT3e9_<k>.npz
 7 IN7.npz  if there: crops by lot on OPEN windows, the rehearsal for list 6 (same)        -> OUT7e9_<k>.npz
 
 4 IN2.npz  the plain looks of the real crops of list 1, answer only                          -> OUT2e9_<k>.npz (i = index into IN2)"""
import sys,os,time,hashlib; sys.path[:0]=['LABS/copy','LABS/checks/work/runon/studio']; import numpy as np,torch,studio,inner
H='LABS/inkphysics'; C=f'{H}/big/CARD'; dev=sys.argv[1]; N=int(sys.argv[2]) if len(sys.argv)>2 else 10**9; LIMIT=float(os.environ.get('LIMIT','1080')); T=time.time(); cp='' if dev=='mps' else 'cpu'; W=f'{C}/epoch9.safetensors'; assert os.path.getsize(W)==893443900 and hashlib.sha256(open(W,'rb').read()).hexdigest()=='ffffbf4fcb2f1eb91940a6899366cd0d22b2ea03987270d07dPLACE_B205dbd91145','not the file the maker names'; studio.WEIGHTS=W; I=inner.Inner(dev); print(f'epoch 9 loaded {time.time()-T:.0f}s',flush=True); cell=lambda p:(lambda q:np.log(q/(1-q)).reshape(len(q),6,16,6,16).mean((2,4)).reshape(len(q),36))(np.clip(p,1e-5,1-1e-5)); y=np.load(f'{C}/IN2.npz'); lk=np.flatnonzero(np.isin(y['arm'],('lr','ud','r180'))); L=(('',lambda:np.load(f'{C}/IN.npz')['v'],True,None),('4',lambda:np.load(f'{C}/IN4.npz')['v'],True,None),*([('5',lambda:np.load(f'{C}/IN5.npz')['v'],True,None)] if os.path.exists(f'{C}/IN5.npz') else []),*([('7',lambda:np.load(f'{C}/IN7.npz')['v'],True,None)] if os.path.exists(f'{C}/IN7.npz') else []),*([('6',lambda:np.load(f'{C}/IN6.npz')['v'],True,None)] if os.path.exists(f'{C}/IN6.npz') else []),('3',lambda:np.load(f'{C}/IN3.npz')['v'],False,None),('2',lambda:np.load(f'{C}/IN2.npz')['v'][lk],False,lk)); stop=False
for l,get,ins,idx in L:
    if stop: break
    V=get()[:N]; t=time.time(); n0=0
    for a in range(0,len(V),100):
        f=f'{C}/OUT{l}{cp}e9_{a//100}.npz'
        if os.path.exists(f): continue
        if time.time()-T>LIMIT: print('STOPPED BY THE CLOCK at list',l or '1',a,flush=True); stop=True; break
        P=[];R=[];bs=4
        for i in range(a,min(a+100,len(V)),bs):
            p,q=I(V[i:min(i+bs,a+100,len(V))],ins); P.append(p); n0+=len(p)
            if ins: R.append(q.reshape(len(p),6,4,6,4,1360).mean((2,4)).reshape(len(p),36,1360).astype(np.float16))
        P=np.concatenate(P); d=dict(logit=cell(P)); d.update(rows=np.concatenate(R)) if ins else d.update(p=P.astype(np.float16)) if l=='3' else None; d.update(i=idx[a:a+100]) if idx is not None else None; np.savez(f+'.tmp.npz',**d); os.replace(f+'.tmp.npz',f)
    if n0: print('list',l or '1',n0,'windows',f'{(time.time()-t)/n0:.2f} s each, clock {time.time()-T:.0f}s',flush=True)
    del V
print('DONE' if not stop else 'NOT ALL READ',f'{time.time()-T:.0f}s')

"""scan.py SPEC.json K N: many recipes for fineink.py on the same 8 bare host patches and the same 24 strokes; answer of the four small nets taught on REAL ink (probe.py), made less untouched, and the mean change of grey in the coarse layers under and at the face. Fast way to see which FORM of ink such a net takes for ink."""
import sys,os,json,time; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,fineink as FI,mach as M,patch as P,surf as SF,probe as PB,ink; from scipy import ndimage as ndi
H=P.H; sp=json.load(open(sys.argv[1])); ks=list(sp)[int(sys.argv[2])::int(sys.argv[3])]; L=json.load(open(f'{H}/out/BARE92.json')); HO=[0,3,8,14,21,30,47,60]; R={k:[] for k in ks}; G={k:[] for k in ks}; t=time.time()
for j in HO:
    z=np.load(f'{H}/big/HOST/{j}.npz')
    if 'bad' in z.files: continue
    d=np.load(M.pf(L[j])); F=d['F2']; h,w=F.shape[1]//2*2,F.shape[2]//2*2; F=F[:,:h,:w]; sh=z['sh'][:3]; V=SF.binned(F.astype(np.float32)); mid=54.-sh[0]*9.362/2.399; _,bot=SF.faces(V,68.,mid); face=np.kron(bot,np.ones((2,2))); RHO=FI.matter2(F)[0]; C=z['C']; c=PB.ask(C); yy,xx=(np.clip(np.round(P.f2c(np.arange(F.shape[a+1])+d['F2at'][a],'F2')-sh[a+1]-d['at'][a]).astype(int),0,175) for a in (0,1)); fc=ink.face(C.astype(np.float32)); ok=np.isfinite(fc)
    for v in range(3):
        m=z[f'm{v}']; fu=m.reshape(11,16,11,16).mean((1,3))>.9; fu[[0,-1]]=0; fu[:,[0,-1]]=0
        if fu.sum()<3: continue
        for k in ks:
            dC=FI.stroke(F,face,RHO,m[np.ix_(yy,xx)],d['at'],d['F2at'],sh,sp[k],1000*j+v); Q=np.where(C>0,np.clip(np.rint(C+dC),1,255),0).astype(np.uint8); R[k].append((PB.ask(Q)-c)[:,fu].mean(1)); u=np.round(fc[None]-np.arange(17)[:,None,None]); G[k].append([dC[(u==q)&(m&ok)[None]].mean() for q in (-1,0,1,2,3)])
for k in ks: r=np.array(R[k]); print(f'{k:34s} answer {r.mean():+.2f} +-{r.mean(1).std()/len(r)**.5:.2f}  by net {r.mean(0).round(2).tolist()}  grey at -1 0 1 2 3 px inside {np.mean(G[k],0).round(1).tolist()}',flush=True)
print(f'{time.time()-t:.0f}s')

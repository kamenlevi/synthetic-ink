"""hosts4.py K N: as hosts.py, with FILM C (out/INK_FILM_C.json: thickness, depth, spots and strength measured in the fine scan; every stroke draws its own strength, log-even .17 to .7, loose matter cleared by half of that): lessons of the SECOND generator: for each bare host patch (out/BARE92.json, fine and coarse scan, no real ink) made ink over the whole inner patch, three shares of cover drawn by lot (log-even .1 to 1) and 'wrong' twins; 42 numbers a cell of the coarse stack untouched and with ink; and the coarse stacks themselves for nets that look at pictures. -> big/HOST4/<j>.npz"""
import sys,os,json,time; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,fineink as FI,mach as M,patch as P,feats as FE,surf as SF,strokes as ST; from scipy import ndimage as ndi
H=P.H; k,n=int(sys.argv[1]),int(sys.argv[2]); L=json.load(open(f'{H}/out/BARE92.json')); W=json.load(open(f'{H}/out/OPEN_WINDOWS.json')); key={(w[0],w[1],w[2]):i for i,w in enumerate(W)}; pos={(w[5],w[6]):i for i,w in enumerate(W)}; os.makedirs(f'{H}/big/HOST4',exist_ok=True); t=time.time(); FB=json.load(open(f'{H}/out/INK_FILM_C.json'))
for j in (range(k,len(L),n) if n>0 else range(len(L)-1,-1,-1)):
    l=L[j]; f=f'{H}/big/HOST4/{j}.npz'
    if os.path.exists(f): continue
    while not os.path.exists(M.pf(l)): time.sleep(5)
    try: d=np.load(M.pf(l)); d={q:d[q] for q in d.files}
    except Exception: time.sleep(10); d=np.load(M.pf(l)); d={q:d[q] for q in d.files}
    sh,r,_=M.rough(d,'F2',(0,0,0))
    if r<.8: np.savez(f,bad=1); print(j,'no match',round(r,2),flush=True); continue
    F=d['F2']; h,w=F.shape[1]//2*2,F.shape[2]//2*2; F=F[:,:h,:w]; V=SF.binned(F.astype(np.float32)); mid=54.-sh[0]*9.362/2.399; top,bot=SF.faces(V,68.,mid); face=np.kron(bot,np.ones((2,2))); RHO=FI.matter2(F)[0]; C=d['C'][6:23]; X,nn=FE.raw(C); rng=np.random.default_rng([12,j]); o=dict(C=C,X=X.astype(np.float32),win=pos[l[5],l[6]],sh=np.append(sh,r)); yy,xx=(np.clip(np.round(P.f2c(np.arange(F.shape[a+1])+d['F2at'][a],'F2')-sh[a+1]-d['at'][a]).astype(int),0,175) for a in (0,1))
    for v in range(3):
        m=np.zeros((176,176),bool); s=ST.one(rng,360); a,b=s.shape; y0,x0=int(rng.integers(max(8,20-a//2),max(9,150-a//2))),int(rng.integers(max(8,20-b//2),max(9,150-b//2))); s=s[:176-y0,:176-x0]>0; m[y0:y0+s.shape[0],x0:x0+s.shape[1]]=s; share=float(np.exp(rng.uniform(np.log(.17),np.log(.7)))); dC=FI.stroke(F,face,RHO,m[np.ix_(yy,xx)],d['at'],d['F2at'],sh,dict(FB,share=share,comb=share/2),int(rng.integers(1<<30))); Q=np.where(C>0,np.clip(np.rint(C+dC),1,255),0).astype(np.uint8); Y,_=FE.raw(Q); o[f'm{v}'],o[f'share{v}'],o[f'V{v}'],o[f'Y{v}']=m,share,Q,Y.astype(np.float32)
    np.savez(f+'.part.npz',**o); os.replace(f+'.part.npz',f)
    if j%5==0: print(j,round(r,3),f'{time.time()-t:.0f}s',flush=True)
print('DONE',k)

"""rivals.py SCROLL K N: the lessons that must teach WORSE than calculated ink, on the same strokes and lots as d2_lesson.py's R7: nophys = the same film through a plain blur (1.05 px, the blur inside the real response) instead of the scan's own response; rough = no ink, papyrus' own fine pattern 15 % stronger under the stroke; loose = the final film on a surface loosened as measured under real ink (loosen.py, share .37 to 1.1): not a rival but the next version. No label is read. -> big/D2/RV_<pack>_<i>.npz"""
import sys,json,os,time; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,feats as FE,ink,pub,rd,face2 as F2; from scipy import ndimage as ndi
H=pub.H; A='DISK/Prizes/atra9'; sc,k,n=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); par,fc=json.load(open(f'{H}/out/SPEC_R7.json'))['stranger']; par={a:tuple(x) if isinstance(x,list) else x for a,x in par.items()}; K9=(('sb',1.0),('s',1.1075),('E',116.),('true',1245.)); P9=dict(thr=80.5,K=K9,air=47.5); P8=dict(thr=82.5,air=49.5); t=time.time(); c=lambda a:a.reshape(64,16,64,16).mean((1,3)); g=np.zeros((15,15,15),np.float32); g[7,7,7]=1; BL=ndi.gaussian_filter(g,1.05).astype(np.float32); BL/=BL.sum()
L=[(f'y139{r[5]}',r[6],dict(thr=78.),f'{H}/big/L_a/{j}.npz') for j,r in enumerate(json.load(open(f'{H}/out/OPEN_WINDOWS.json'))) if os.path.exists(f'{H}/big/L_a/{j}.npz')] if sc=='0139' else [(p,i,q,f'{H}/big/D2/{p}_{i}.npz') for p,m,q in {'0841':[('new0841a',35,P8)],'0009B':[('new0009b',150,P9),('new0009b2',70,P9)]}[sc] for i in range(m)]
for p,i,q,zf in L[k::n]:
    f=f'{H}/big/D2/RV_{p}_{i}.npz'
    if os.path.exists(f): continue
    z=np.load(zf); m=np.unpackbits(z['m'])[:1<<20].reshape(1024,1024).astype(bool); w=z['full']>.9
    if not w.any(): continue          # no stroke on this window
    v=rd.win(f'{A}/{p}/v.npy',i); fa=(F2.half(v,q['thr'])[0]+fc['shift']).astype(np.float32); say=lambda W:FE.raw(np.where(v>0,np.clip(np.rint(W),1,255),0).astype(np.uint8))[0].astype(np.float32); R={}; kn=q.get('K','physics'); ink.kern(kn,7); own=ink._K[kn,7]
    for nm,ex,kr in (('nophys',{},BL),('loose',dict(looserange=(.37,1.1)),own)): ink._K[kn,7]=kr; d,M,_=ink.change(v,m,dict(par,**q,**ex),seed=int(i),f=fa); C=c(np.abs(M)); R['Y_'+nm]=say(v+d); R['M_'+nm]=(C/max(np.median(C[w]),1e-6)).astype(np.float32)
    ink._K[kn,7]=own; o=ndi.gaussian_filter(m.astype(np.float32),1.5); V=v.astype(np.float32); R['Y_rough']=say(V+.15*o*(V-ndi.gaussian_filter(V,(0,3,3)))); R['M_rough']=np.ones((64,64),np.float32); np.savez(f+'.tmp.npz',**R); os.replace(f+'.tmp.npz',f)
print('DONE',sc,k,f'{time.time()-t:.0f}s')

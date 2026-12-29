"""make_d2r.py K N PACK: test D2 material, second part: the same strokes with a mass drawn for each by lot, log-even from 5 to 100 grey px. (make_d2.py is the first part) For every window of a pack of another scroll: 42 numbers as it is, and with calculated ink (numbers of PHerc 0139, machine of THIS scan) laid at random places of ANY papyrus (no label is read: where ink already is isn't known). -> big/D2/<pack>_<i>.npz"""
import sys,os,json,time; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import numpy as np,feats as FE,ink,strokes as ST,fast,pub
H=pub.H; A='DISK/Prizes/atra9'; k,n,pk=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3]; SC={'new0009b':dict(thr=80.5,K=(('sb',1.0),('s',1.1075),('E',116.),('true',1245.))),'new0009b2':dict(thr=80.5,K=(('sb',1.0),('s',1.1075),('E',116.),('true',1245.))),'new0841a':dict(thr=82.5)}[pk]
v=np.load(f'{A}/{pk}/v.npy',mmap_mode='r'); P=fast.tup(json.load(open(f'{H}/out/INK_0139.json'))); os.makedirs(f'{H}/big/D2',exist_ok=True); t=time.time(); V_={'calc':{},'nophase':dict(K=tuple(SC.get('K',()))+(('true',0.),)),'other':dict(side=-1,mid=8.5)}
if 'K' not in SC: V_['nophase']=dict(K=(('true',0.),))
for i in range(k,len(v),n):
    f=f'{H}/big/D2/{pk}_{i}.npz'; g=f'{H}/big/D2/R_{pk}_{i}.npz'
    if os.path.exists(g): continue
    while not os.path.exists(f): time.sleep(5)
    z=np.load(f); m=np.unpackbits(z['m'])[:1<<20].reshape(1024,1024).astype(bool); V=np.asarray(v[i]); d,M,fc=ink.change(V,m,dict(P,**SC,massrange=(5.,100.)),seed=i); Y,_=FE.raw(np.where(V>0,np.where(np.abs(d)<.02,V,np.clip(np.rint(V+d),1,255)),0).astype(np.uint8)); np.savez(g+'.part.npz',Y=Y.astype(np.float32),M=M.reshape(64,16,64,16).mean((1,3)).astype(np.float32)); os.replace(g+'.part.npz',g)
    if i%20==0: print('range',pk,i,f'{time.time()-t:.0f}s',flush=True)
print('DONE',pk,k)

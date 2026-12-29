"""stranger_small.py ARM SEED: a STAND-IN for epoch 9, on the processor: a small picture net (net.py, 107,000 weights) that learns real ink of 0841 and 0009B only and has never seen a letter of 0139. Does calculated ink on 0139's own papyrus make it read 0139 better? Every step: 8 pairs (real inked crop, bare crop of the same window) and, but for arm R, 4 pairs from 0139's open half (lesson4.py), stroke against ITS OWN twin, so that no place is taught:
 R real ink only | RC + light film on a loosened surface (r8) | RK + CONTROL, the same film and a slide that follows nothing (m8) | RF + the stranger's film alone (r7)
Same real crops, same order, 1,000 steps for all arms of a seed. Judged on 668 crops of 0139 (IN.npz real and IN3.npz), windings no lesson came from? NO: L4 lies on the open half's papyrus, the crops too; twins teach no letter, and no label of 0139 is used but to keep made strokes off real ink. -> big/N/SS_<arm>_<seed>.npz"""
import sys,os,json,time; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,torch,net as NN,feats as FE,rd; import torch.nn.functional as F; torch.set_num_threads(1); H='LABS/inkphysics'; A='DISK/Prizes/atra9'; RO=f'{H}/big/N/RO.npz'
def real_lesson(n=1400):
    r=np.random.default_rng(840); X=[];Y=[];M=[]; L=[('new0841a',i) for i in range(35)]*4+[('new0009b',i) for i in range(150)]+[('new0009b2',i) for i in range(70)]; share=lambda q,v:(q==v).reshape(64,16,64,16).mean((1,3)); t=time.time()
    for p,i in [L[k] for k in r.permutation(len(L))]*2:
        if len(X)>=2*n: break
        b=rd.win(f'{A}/{p}/b0.npy',i); I,J=share(b,1),share(b,0); c=np.argwhere(I>.9); e=np.argwhere((np.lib.stride_tricks.sliding_window_view(J>.95,(8,8)).mean((2,3))>.7)&~np.lib.stride_tricks.sliding_window_view(I>0,(8,8)).any((2,3)))
        if len(c)<4 or len(e)<1: continue
        v=rd.win(f'{A}/{p}/v.npy',i); ok=(v>0).all(0).reshape(64,16,64,16).mean((1,3))>.9
        for _ in range(4):
            y,x=c[r.integers(len(c))]; y,x=int(np.clip(y-r.integers(1,7),0,56)),int(np.clip(x-r.integers(1,7),0,56)); q=np.s_[y:y+8,x:x+8]; on=I[q]>.9; u,w=e[r.integers(len(e))]; k=np.s_[u:u+8,w:w+8]
            if on[1:7,1:7].sum()<3: continue
            X+=[v[:,y*16:y*16+128,x*16:x*16+128].copy(),v[:,u*16:u*16+128,w*16:w*16+128].copy()]; Y+=[on.astype(np.float32),np.zeros((8,8),np.float32)]; M+=[((on|(J[q]>.95))&ok[q]).astype(np.float32),((J[k]>.95)&ok[k]).astype(np.float32)]
    np.savez(RO,x=np.array(X[:2*n],np.uint8),y=np.array(Y[:2*n]),m=np.array(M[:2*n])); print('real lesson',len(X)//2,'pairs',f'{time.time()-t:.0f}s',flush=True)
if __name__=='__main__':
    if sys.argv[1]=='lesson': real_lesson(); sys.exit()
    arm,seed=sys.argv[1],int(sys.argv[2]); out=f'{H}/big/N/SS_{arm}_{seed}.npz'; ST=int(os.environ.get('STEPS','1000')); t=time.time(); z=np.load(RO); x,y,m=z['x'],z['y'],z['m']; ink={'RC':0,'RF':1,'RK':3}.get(arm); LX=[np.load(f'{H}/big/N/{l}_x.npy',mmap_mode='r') for l in ('L4a','L4b')]; LY=[np.load(f'{H}/big/N/{l}_y.npz') for l in ('L4a','L4b')]; LY=[(q['Y'],q['M']) for q in LY]; torch.manual_seed(seed); r=np.random.default_rng([seed,1]); rc=np.random.default_rng([seed,2]); n=NN.Net(32); o=torch.optim.AdamW(n.parameters(),lr=2e-3,weight_decay=.02); sch=torch.optim.lr_scheduler.OneCycleLR(o,2e-3,total_steps=ST,pct_start=.2); ls=[]
    for s in range(ST):
        i=r.integers(0,len(x)//2,8); X=[x[2*i],x[2*i+1]]; Y=[y[2*i],y[2*i+1]]; M=[m[2*i],m[2*i+1]]; fl=r.random(2)<.5
        if ink is not None:
            for j in rc.integers(0,1200,4): a,k=(0,j) if j<600 else (1,j-600); X.append(np.array(LX[a][[6*k+ink,6*k+4]])); Y.append(LY[a][0][[6*k+ink,6*k+4]]); M.append(LY[a][1][[6*k+ink,6*k+4]])
        X,Y,M=(torch.from_numpy(np.concatenate(q)) for q in (X,Y,M)); X=NN.norm(X.float()); M=M.clone(); M[:,0]=M[:,-1]=0; M[:,:,0]=M[:,:,-1]=0
        for d,f in zip((-1,-2),fl):
            if f: X,Y,M=X.flip(d),Y.flip(d),M.flip(d)
        l=F.binary_cross_entropy_with_logits(n(X),Y,reduction='none'); loss=((l*M*Y).sum()/(M*Y).sum().clamp(min=1)+(l*M*(1-Y)).sum()/(M*(1-Y)).sum().clamp(min=1))/2; o.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(n.parameters(),1.); o.step(); sch.step(); ls.append(float(loss.detach()))
        if s in (20,200,600): print(arm,seed,'step',s,f'loss {np.mean(ls[-50:]):.3f}',f'{time.time()-t:.0f}s',flush=True)
    n=n.eval(); say=lambda V:np.concatenate([n(NN.norm(torch.from_numpy(np.pad(V[a:a+32],((0,0),(0,17-V.shape[1]),(0,0),(0,0)),mode='edge')).float())).numpy()[:,1:7,1:7].reshape(-1,36) for a in range(0,len(V),32)])
    with torch.inference_mode(): A_=np.load(f'{H}/big/CARD/IN.npz'); B_=np.load(f'{H}/big/CARD/IN3.npz')['v']; k=A_['kind']=='real'; np.savez(out,a=say(A_['v'][k]),b=say(B_),loss=np.array(ls,np.float32))
    print('DONE',arm,seed,f'loss {np.mean(ls[-50:]):.3f} {time.time()-t:.0f}s')

"""card_teach.py JOBS.json [cpu]: many small pixel nets in one turn of the card, taught as net.py teaches them (same net, same steps, same rate), then each reads the stored windows of big/CARD/<set>.npy. A job: {"name", "lesson" (or a list of them), "seed", "use": "pairs" (stroke + twin) | "free" (stroke + other bare place) | "both" | "place" (CONTROL: the twin without ink called ink, against other bare places: only the place can be learned), "epochs", "width"}. A lesson stored in threes (lesson3.py) holds stroke, twin, other bare place; one in twos holds stroke, twin or real ink, bare; one in sixes (lesson4.py) holds four inks, twin, other, and the job's "ink" 0 to 3 says which. Jobs whose maps exist are passed over; stops by itself after LIMIT seconds. -> big/N/net_<name>.pt, big/N/<set>_<name>.npy"""
import sys,os,json,time; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,torch,net as NN; import torch.nn.functional as F
H='LABS/inkphysics'; DEV='cpu' if 'cpu' in sys.argv else 'mps'; LIMIT=float(os.environ.get('LIMIT','1080')); T0=time.time(); J=json.load(open(sys.argv[1])); SETS=[s for s in os.environ.get('SETS','open,up').split(',') if os.path.exists(f'{H}/big/CARD/{s}.npy')]; assert SETS,'no windows to read'; Vs={s:np.load(f'{H}/big/CARD/{s}.npy',mmap_mode='r') for s in SETS}; sync=(lambda:torch.mps.synchronize()) if DEV=='mps' else (lambda:None); torch.set_num_threads(1)
def load(l):
    x=np.load(f'{H}/big/N/{l}_x.npy',mmap_mode='r'); z=np.load(f'{H}/big/N/{l}_y.npz'); return x,z['Y'],z['M'],6 if l.startswith('L4') else 3 if l.startswith('L3') else 2
def teach(j):
    A=[load(l) for l in (j['lesson'] if isinstance(j['lesson'],list) else [j['lesson']])]; torch.manual_seed(j['seed']); r=np.random.default_rng(j['seed']); n=NN.Net(j.get('width',32)).to(DEV); use=j.get('use','pairs'); I=[]
    for k,(x,y,m,g) in enumerate(A):
        for i in range(len(x)//g): I.append((k,i))
    I=np.array(I); per=3 if use=='both' and all(a[3]>=3 for a in A) else 2; bs=16//per; ep=j.get('epochs',8); steps=ep*(len(I)//bs); o=torch.optim.AdamW(n.parameters(),lr=2e-3,weight_decay=.02); sch=torch.optim.lr_scheduler.OneCycleLR(o,2e-3,total_steps=steps,pct_start=.2); c0=j.get('steps0',0); L=[]; t=time.time(); acc=torch.zeros((),device=DEV); cnt=0
    for e in range(ep):
        p=r.permutation(len(I))
        for b in range(len(I)//bs):
            q=I[p[b*bs:(b+1)*bs]]; X=[];Y=[];M=[]
            for k,i in q:
                x,y,m,g=A[k]; S_,T_,O_=(j.get('ink',0),4,5) if g==6 else (0,1,2); pick=[0,1] if g==2 else [S_,T_] if use=='pairs' else [S_,O_] if use=='free' else [T_,O_] if use=='place' else [S_,T_,O_]
                for u in pick: X.append(x[i*g+u]); Y.append(y[i*g] if use=='place' and u==T_ else y[i*g+u]); M.append(m[i*g+u])
            x=torch.from_numpy(np.stack(X)).to(DEV).float(); y=torch.from_numpy(np.stack(Y)).to(DEV); m=torch.from_numpy(np.stack(M)).to(DEV).clone(); x=NN.norm(x); m[:,0]=m[:,-1]=0; m[:,:,0]=m[:,:,-1]=0
            for d in (-1,-2):
                if r.random()<.5: x,y,m=x.flip(d),y.flip(d),m.flip(d)
            z=n(x); w1=(m*y).sum().clamp(min=1); w0=(m*(1-y)).sum().clamp(min=1); l=F.binary_cross_entropy_with_logits(z,y,reduction='none'); loss=((l*m*y).sum()/w1+(l*m*(1-y)).sum()/w0)/2; o.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(n.parameters(),1.); o.step(); sch.step(); acc=acc+loss.detach(); cnt+=1
        if e==ep-1 or e%4==3: L.append(round(float(acc)/cnt,3)); acc=acc*0; cnt=0
    return n.eval(),L,steps,time.time()-t
def read(n,V,step=96):
    out=np.zeros((len(V),64,64),np.float32); T=[(y,x) for y in range(0,1024,step) for x in range(0,1024,step)]
    with torch.inference_mode():
        for w in range(len(V)):
            P=torch.from_numpy(np.pad(np.asarray(V[w]),((0,0),(16,112),(16,112)),mode='reflect')).to(DEV); x=torch.stack([P[:,y:y+128,x:x+128] for y,x in T]).float(); z=torch.cat([n(NN.norm(x[a:a+64])) for a in range(0,len(T),64)])[:,1:7,1:7].cpu().numpy()
            for (y,x_),q in zip(T,z): a,b=y//16,x_//16; h,k=out[w,a:a+6,b:b+6].shape; out[w,a:a+6,b:b+6]=q[:h,:k]
    return out
for j in J:
    if all(os.path.exists(f'{H}/big/N/{s}_{j["name"]}.npy') for s in SETS): continue
    if time.time()-T0>LIMIT: print('STOPPED BY THE CLOCK before',j['name'],flush=True); break
    f=f'{H}/big/N/net_{j["name"]}.pt'
    if os.path.exists(f): n=NN.Net(j.get('width',32)); n.load_state_dict(torch.load(f,map_location='cpu')); n=n.to(DEV).eval(); s='stored'
    else: n,L,st,t=teach(j); sync(); torch.save({k:v.cpu() for k,v in n.state_dict().items()},f); s=f'loss {L} {st} steps {t:.0f}s'
    t=time.time()
    for q in SETS:
        g=f'{H}/big/N/{q}_{j["name"]}.npy'
        if not os.path.exists(g): np.save(g,read(n,Vs[q]))
    print(j['name'],s,f'read {time.time()-t:.0f}s, clock {time.time()-T0:.0f}s',flush=True)
print('DONE',f'{time.time()-T0:.0f}s')

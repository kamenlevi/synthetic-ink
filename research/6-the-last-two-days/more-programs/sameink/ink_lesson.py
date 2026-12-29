"""ink_lesson.py ARM SEED [STEPS] : one small picture reader taught on ARM's food alone, judged on real ink it never met (the test page). Start ONLY with python -P, through mem_gate. It ends itself above STOP_GB of its own memory."""
import os,sys,glob,time,resource; os.environ['OMP_NUM_THREADS']='1'; import numpy as np,torch,torch.nn as nn,torch.nn.functional as F; torch.set_num_threads(1)
D='LABS/sameink/run/'; arm,seed=sys.argv[1],int(sys.argv[2]); STEPS=int(sys.argv[3]) if len(sys.argv)>3 else 1400; STOP_GB=3.
def peak():
    g=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e9
    if g>STOP_GB: print('STOPPED BY ITSELF at',round(g,2),'GB',flush=True); os._exit(9)
    return round(g,2)
def load(k): z=[np.load(f) for f in sorted(glob.glob(f'{D}T_{k}_*.npz'))]; return np.concatenate([a['x'] for a in z]),np.concatenate([a['y'] for a in z])
S=[load(k) for k in arm.split('+')]; torch.manual_seed(seed); r=np.random.default_rng(seed)
class N(nn.Module):
    def __init__(s,c=32): super().__init__(); s.a=nn.Conv2d(16,c,3,padding=1); s.b=nn.ModuleList([nn.Conv2d(c,c,3,padding=d,dilation=d) for d in (1,2,4,8,4,2,1)]); s.n=nn.ModuleList([nn.GroupNorm(4,c) for _ in range(7)]); s.o=nn.Conv2d(c,1,1)
    def forward(s,x):
        x=s.a(x)
        for b,n in zip(s.b,s.n): x=x+b(F.silu(n(x)))
        return s.o(F.silu(x))[:,0]
prep=lambda x:(torch.from_numpy(x.astype(np.float32)).clamp(0,200)-100)/40; m=N(); o=torch.optim.AdamW(m.parameters(),2e-3,weight_decay=1e-2); L=torch.optim.lr_scheduler.OneCycleLR(o,4e-3,total_steps=STEPS,pct_start=.15); t=time.time()
for k in range(STEPS):
    xs=[];ys=[]
    for b in range(12):
        x,y=S[b%len(S)]; i=int(r.integers(len(x))); a,c=(int(v) for v in r.integers(0,128-88,2)); X,Y=x[i][:,a:a+88,c:c+88],y[i][a:a+88,c:c+88]
        if r.random()<.5: X,Y=X[:,::-1],Y[::-1]
        if r.random()<.5: X,Y=X[:,:,::-1],Y[:,::-1]
        d=int(r.integers(-1,2)); X=np.roll(X,d,0); X=np.clip((X.astype(np.float32)-100)*r.uniform(.85,1.15)+100+r.uniform(-8,8),0,255); xs.append(X.copy()); ys.append(Y.copy())
    x,y=prep(np.stack(xs)),torch.from_numpy(np.stack(ys)); p=m(x); w=y!=255; pos=(y==1)&w; l=F.binary_cross_entropy_with_logits(p,(y==1).float(),reduction='none'); l=(l[pos].mean() if pos.any() else 0)+(l[w&~pos].mean() if (w&~pos).any() else 0); o.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(m.parameters(),1.); o.step(); L.step()
    if k%100==0 or k==20: print(arm,seed,k,round(time.time()-t),'s, peak',peak(),'GB',flush=True)
x,y=load('judge'); m.eval(); P=[]
with torch.no_grad():
    for i in range(0,len(x),4): P.append(m(prep(x[i:i+4])).numpy()); peak()
np.save(f'{D}P_{arm}_{seed}.npy',np.concatenate(P).astype(np.float16)); print('DONE',arm,seed,'weights',sum(v.numel() for v in m.parameters()),round(time.time()-t),'s, peak',peak(),'GB',flush=True)

"""reader12.py : reader211s.py, one change: the windows of a food are taken in turn, all once in a new order by lot before any comes again (the test rules: no painted window more than twice in a lesson); the same for every food.
reader211s.py : reader211.py, letter for letter, but the taught weights are stored too (run/W211_NAME_SEED.pt), so a further place needs no new lesson.
reader211.py NAME FOOD[+FOOD] JUDGE SEED [STEPS] : the small reader of ink_lesson.py (same net, start, loss, pace, turns; dilated layers computed as plain ones on interleaved grids: the same numbers, three times faster) with two switches: VAR=1 variety drawn anew for every crop (size, turn, bend, depth, stretch in depth, greys by depth), CROP/BATCH smaller for tuning.
FOOD, JUDGE: names of run/R211_*.npz (x uint8 [n,16,128,128], y 1 ink 0 bare 255 open, piece). Stores run/A211_NAME_SEED.npy; prints the score only for judges out of PLACE_A (tuning); PLACE_B is only stored. Start with python -P through mem_gate; ends itself above 3 GB."""
import os,sys,time,resource; os.environ['OMP_NUM_THREADS']='1'; os.environ['VECLIB_MAXIMUM_THREADS']='1'; import numpy as np,torch,torch.nn as nn,torch.nn.functional as F,cv2; torch.set_num_threads(1); cv2.setNumThreads(1)
R='LABS/sameink/run/'; name,food,judge,seed=sys.argv[1],sys.argv[2],sys.argv[3],int(sys.argv[4]); STEPS=int(sys.argv[5]) if len(sys.argv)>5 else 500; E=os.environ; VAR=float(E.get('VAR',0)); CR=int(E.get('CROP',88)); BA=int(E.get('BATCH',12)); f4=np.float32
def peak():
    g=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e9
    if g>3.: print('STOPPED BY ITSELF at',round(g,2),'GB',flush=True); os._exit(9)
    return round(g,2)
def load(k): z=np.load(R+f'R211_{k}.npz'); return z['x'],z['y'],z['piece']
S=[load(k) for k in food.split('+')]; torch.manual_seed(seed); r=np.random.default_rng(seed)
class DC(nn.Conv2d):
    """3 x 3, dilation d, computed on d x d interleaved grids"""
    def forward(s,x):
        d=s.dilation[0]; B,C,H,W=x.shape; h,w=-(-H//d)*d,-(-W//d)*d
        if d==1: return F.conv2d(x,s.weight,s.bias,padding=1)
        x=F.pad(x,(0,w-W,0,h-H)) if (h,w)!=(H,W) else x; y=x.reshape(B,C,h//d,d,w//d,d).permute(0,3,5,1,2,4).reshape(B*d*d,C,h//d,w//d); y=F.conv2d(y,s.weight,s.bias,padding=1); return y.reshape(B,d,d,-1,h//d,w//d).permute(0,3,4,1,5,2).reshape(B,-1,h,w)[:,:,:H,:W]
class N(nn.Module):
    def __init__(s,c=32): super().__init__(); s.a=nn.Conv2d(16,c,3,padding=1); s.b=nn.ModuleList([DC(c,c,3,padding=d,dilation=d) for d in (1,2,4,8,4,2,1)]); s.n=nn.ModuleList([nn.GroupNorm(4,c) for _ in range(7)]); s.o=nn.Conv2d(c,1,1)
    def forward(s,x):
        x=s.a(x)
        for b,n in zip(s.b,s.n): x=x+b(F.silu(n(x)))
        return s.o(F.silu(x))[:,0]
prep=lambda x:(torch.from_numpy(x.astype(f4)).clamp(0,200)-100)/40
def vary(X,Y,a,c):
    """crop a, c of a window under a new look: size .84 to 1.19, turn up to 14 degrees, a smooth bend of some 2 px, depth moved by up to 1.6 layers and stretched by up to 12 %, greys and contrast changed smoothly by depth. Ink, paper and label go together, so nothing of it tells ink from bare"""
    v=VAR; g=np.exp(r.uniform(-.175,.175)*v); t=np.deg2rad(r.uniform(-14,14)*v); h=CR/2; yy,xx=np.indices((CR,CR),f4)-h+.5; ca,sa=np.cos(t)*g,np.sin(t)*g; b=[cv2.resize(r.normal(size=(5,5)).astype(f4),(CR,CR),interpolation=cv2.INTER_CUBIC)*2.*v for _ in range(2)]; my=(ca*yy-sa*xx+b[0]+a+h-.5).astype(f4); mx=(sa*yy+ca*xx+b[1]+c+h-.5).astype(f4)
    Z=np.moveaxis(X,0,2); A=np.concatenate([cv2.remap(Z[:,:,k:k+4],mx,my,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT_101) for k in range(0,16,4)],2); L=cv2.remap(Y,mx,my,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT,borderValue=255); H=cv2.remap((X.min(0)==0).astype(np.uint8),mx,my,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT,borderValue=1); L=np.where(H>0,255,L).astype(np.uint8)
    q=8+(np.arange(16)-8)*np.exp(r.uniform(-.12,.12)*v)+r.uniform(-1.6,1.6)*v; k=np.clip(np.floor(q).astype(int),0,14); w=np.clip(q-k,0,1).astype(f4); M=np.zeros((16,16),f4); M[np.arange(16),k]+=1-w; M[np.arange(16),k+1]+=w; A=A.astype(f4)@M.T
    s=lambda sd:np.interp(np.arange(16),[0,4,8,12,15],r.normal(size=5)*sd*v).astype(f4); m=A.mean((0,1)); A=(A-m)*np.exp(s(.10))+m+s(5.); return np.where(H[None]>0,0,np.moveaxis(A,2,0)),L
QU={}
def turn(f):
    if not QU.get(f): QU[f]=[int(q) for q in r.permutation(len(S[f][0]))]
    return QU[f].pop()
m=N(); o=torch.optim.AdamW(m.parameters(),2e-3,weight_decay=1e-2); L=torch.optim.lr_scheduler.OneCycleLR(o,4e-3,total_steps=STEPS,pct_start=.15); t=time.time(); tc=time.process_time()
for k in range(STEPS):
    xs=[];ys=[]
    for b in range(BA):
        x,y,_=S[b%len(S)]; i=turn(b%len(S)); a,c=(int(v) for v in r.integers(0,128-CR,2))
        if VAR>0: X,Y=vary(x[i],y[i],a,c)
        else: X,Y=x[i][:,a:a+CR,c:c+CR],y[i][a:a+CR,c:c+CR]
        if r.random()<.5: X,Y=X[:,::-1],Y[::-1]
        if r.random()<.5: X,Y=X[:,:,::-1],Y[:,::-1]
        d=int(r.integers(-1,2)); X=np.roll(X,d,0); X=np.clip((X.astype(f4)-100)*r.uniform(.85,1.15)+100+r.uniform(-8,8),0,255); xs.append(X.copy()); ys.append(Y.copy())
    x,y=prep(np.stack(xs)),torch.from_numpy(np.stack(ys)); p=m(x); w=y!=255; pos=(y==1)&w; l=F.binary_cross_entropy_with_logits(p,(y==1).float(),reduction='none'); l=(l[pos].mean() if pos.any() else 0)+(l[w&~pos].mean() if (w&~pos).any() else 0); o.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(m.parameters(),1.); o.step(); L.step()
    if k in (20,) or k%250==0: print(name,seed,k,round(time.time()-t),'s, processor',round(time.process_time()-tc),'s, peak',peak(),'GB',flush=True)
from scipy.stats import rankdata
auc=lambda a,b:(lambda q:(q[:len(a)].sum()-len(a)*(len(a)+1)/2)/len(a)/len(b))(rankdata(np.r_[a,b]))
m.eval(); torch.save({k:v.clone() for k,v in m.state_dict().items()},f'{R}W211_{name}_{seed}.pt')
for J in judge.split('+'):
    x,y,pc=load(J); P=[]
    with torch.no_grad():
        for i in range(0,len(x),4): P.append(m(prep(x[i:i+4])).numpy()); peak()
    P=np.concatenate(P).astype(f4); np.save(f'{R}A211_{name}_{J}_{seed}.npy',P.astype(np.float16))
    if J.startswith('own_PLACE_A'): c=np.array([P[k][y[k]!=255].mean() for k in range(len(P))]); W=P-c[:,None,None]; print('SCORE',name,J,seed,'all',round(float(auc(P[y==1][::7],P[y==0][::7])),3),'inside windows',round(float(auc(W[y==1][::7],W[y==0][::7])),3),flush=True)
print('DONE',name,seed,'steps',STEPS,round(time.time()-t),'s, processor',round(time.process_time()-tc),'s, peak',peak(),'GB',flush=True)

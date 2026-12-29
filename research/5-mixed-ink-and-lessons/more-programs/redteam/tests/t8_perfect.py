"""T8: PERFECT PAINT through our recipe. Made-up papyrus, no scroll data. Scroll A = the public scroll the start reader knows, scroll B = 'Paris 4'. The painted ink IS the real ink (same formula), so a perfect recipe would make paint worth as much as real.
Kept from the pipeline: px.build_net (batch norm), the loss (ink px one half, blank px one half over the whole batch), AdamW 1e-3 / 100 warm-up / cosine, 8 ink + 8 blank crops of A, 8 painted pairs on B with ONLY the two letter outlines labelled (rest 255), twins; score = px.rank_in of the letter minus bare sites.
Changed: half size (crops 64 px), 8 layers, a small reader, 500 fine-tune steps, no 3D first part (each crop is scaled by its own mean and sd, as that part does).
ARMS  pub: A only | paint: as ours | twin: the unpainted twin's blank px weigh as much as the painted ink px | host: the host's own known blank (11+ px from any letter, here 6) is labelled in BOTH twins | none: same crops, all their labels 255 (only the papyrus is seen) | real: share .6 of the 8 ink crops from B's real letters, as AR"""
import os; T=os.environ.get('TH','1'); [os.environ.__setitem__(v,T) for v in ('OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS')]
import sys, json, math, time, numpy as np, cv2
sys.path.insert(0,'LABS/fasteval/code'); import probe as Q
R2=Q.imp('train3p4r2'); cg5,px,a2,run=R2.A.frozen(); import torch, torch.nn.functional as F
torch.set_num_threads(int(T)); cv2.setNumThreads(1); NL,H,TR=8,256,64; px.NL=NL; PROF=np.array([0,0,.5,1,.7,.2,0,0],np.float32)
G=lambda r,s,h=H:(lambda n:n/n.std())(cv2.GaussianBlur(r.standard_normal((h,h)).astype(np.float32),(0,0),s))
def stroke(r):
    k=np.zeros((60,60),np.uint8); L=r.integers(12,34); th=r.random()*np.pi; w=int(np.clip(r.normal(11,3),6,18)); a=(int(30-L/2*np.cos(th)),int(30-L/2*np.sin(th))); b=(int(30+L/2*np.cos(th)),int(30+L/2*np.sin(th))); cv2.line(k,a,b,1,w); 
    if r.random()<.4: cv2.line(k,b,(int(np.clip(b[0]-(b[1]-30),6,54)),int(np.clip(b[1]+(b[0]-30),6,54))),1,w)
    y,x=np.nonzero(k); return k[y.min():y.max()+1,x.min():x.max()+1].astype(bool)
def soft(K): return cv2.GaussianBlur(K.astype(np.float32),(0,0),1.2)
def bare(r,sc):
    fib=cv2.GaussianBlur(r.standard_normal((H,H)).astype(np.float32),(0,0),sigmaX=9 if sc=='A' else 1.2,sigmaY=1.2 if sc=='A' else 9); fib/=fib.std(); com=.5*G(r,2)+.6*fib*(1 if sc=='A' else 1.3)
    b=np.zeros((H,H),np.float32); n=int(r.poisson(6 if sc=='A' else 22))      # look-alikes: bright patches through every layer, commoner in B; not ink
    for _ in range(n): k=stroke(r); y,x=r.integers(0,H-k.shape[0]),r.integers(0,H-k.shape[1]); b[y:y+k.shape[0],x:x+k.shape[1]]=np.maximum(b[y:y+k.shape[0],x:x+k.shape[1]],k)
    b=cv2.GaussianBlur(b,(0,0),1.5); return np.stack([com+.8*G(r,1.2)+.9*b*(1. if sc=='A' else r.normal(1,.15)) for _ in range(NL)])
CH=tuple(int(c) for c in os.environ.get("CH","8,16,24").split(","))
AMP=float(os.environ.get('AMP','.7'))
def window(r,sc,n=9):
    V=bare(r,sc); K=np.zeros((H,H),bool); L=[]
    for _ in range(200):
        if len(L)==n: break
        k=stroke(r); y,x=r.integers(6,H-6-k.shape[0]),r.integers(6,H-6-k.shape[1]); s=(slice(max(y-7,0),y+k.shape[0]+7),slice(max(x-7,0),x+k.shape[1]+7))
        if K[s].any(): continue
        K[y:y+k.shape[0],x:x+k.shape[1]]|=k; L.append((k,(int(y),int(x)),float(AMP*np.exp(r.normal(0,.3)))))
    for k,(y,x),a in L: m=np.zeros((H,H),bool); m[y:y+k.shape[0],x:x+k.shape[1]]=k; V+=a*PROF[:,None,None]*soft(m)
    lab=np.full((H,H),255,np.uint8); lab[cv2.distanceTransform((~K).astype(np.uint8),2,5)>=4]=0; lab[K]=1; return V,lab,L
def crop(r,W,ink):
    V,l,L=W[int(r.integers(len(W)))]
    for _ in range(99):
        if ink: k,(y,x),_a=L[int(r.integers(len(L)))]; p=np.argwhere(k)[int(r.integers(k.sum()))]+(y,x); c=p-r.integers(-10,TR+10,2)
        else: c=r.integers(0,H-TR+1,2)
        if (c<0).any() or (c>H-TR).any(): continue
        q=l[c[0]:c[0]+TR,c[1]:c[1]+TR]
        if ((q==1).sum()>=15)==bool(ink): return V[:,c[0]:c[0]+TR,c[1]:c[1]+TR],q
    return crop(r,W,ink)
def pair(r,HB,host):
    """two twins on bare B papyrus: letter a painted in one, letter b in the other"""
    for _ in range(999):
        V=HB[int(r.integers(len(HB)))]; c=r.integers(0,H-TR+1,2); ka,kb=stroke(r),stroke(r); m=[]
        for k in (ka,kb):
            z=np.zeros((TR,TR),bool)
            if max(k.shape)>TR-4: break
            y,x=r.integers(2,TR-1-k.shape[0]),r.integers(2,TR-1-k.shape[1]); z[y:y+k.shape[0],x:x+k.shape[1]]=k; m.append(z)
        if len(m)<2 or (cv2.dilate(m[0].astype(np.uint8),np.ones((13,13)))>0)[m[1]].any(): continue
        v=V[:,c[0]:c[0]+TR,c[1]:c[1]+TR]; o=[]; far=(cv2.distanceTransform((~(m[0]|m[1])).astype(np.uint8),2,5)>=6)
        for a,b in (m,m[::-1]):
            l=np.full((TR,TR),255,np.uint8); l[far]=0 if host else 255; l[b]=0; l[a]=1; o.append((v+AMP*np.exp(r.normal(0,.3))*PROF[:,None,None]*soft(a),l))
        return o
nz=lambda v:(v-v.mean((1,2,3),keepdims=True))/v.std((1,2,3),keepdims=True)
def batch(arm,s,k,WA,WB,HB):
    X,Y=[],[]
    for j in range(16):
        r=np.random.default_rng([s,k,j]); src=WB if arm=='real' and j<8 and r.random()<.6 else WA; v,l=crop(r,src,j<8); X.append(v);Y.append(l)
    if arm in('paint','twin','host','none'):
        for i in range(8):
            for v,l in pair(np.random.default_rng([s,k,100+i]),HB,arm=='host'): X.append(v); Y.append(np.full_like(l,255) if arm=='none' else l)
    X=np.stack(X).astype(np.float32); r=np.random.default_rng([s,k,999]); X=X*np.exp(r.normal(0,.1,(len(X),1,1,1))).astype(np.float32); return nz(X),np.stack(Y)
def train(net,arm,s,K,W):
    net.train(); o=torch.optim.AdamW(net.parameters(),lr=1e-3,weight_decay=1e-2)
    for k in range(K):
        X,Y=batch(arm,s,k,*W); x,y=torch.from_numpy(X),torch.from_numpy(Y)
        for g in o.param_groups: g['lr']=1e-3*(min(1,(k+1)/min(100,K//5))*.5*(1+math.cos(math.pi*k/K))+.01)
        z=net(x); ink=(y==1).float(); bl=(y==0).float(); l=F.binary_cross_entropy_with_logits(z,ink*.95+(1-ink)*.05,reduction='none')
        if arm=='twin': bl=bl.clone(); bl[16:]*=bl[:16].sum()/ink[:16].sum()            # a twin's px then pushes as hard as a painted one
        loss=.5*(l*ink).sum()/ink.sum()+.5*(l*bl).sum()/bl.sum(); o.zero_grad(); loss.backward(); o.step()
    return net.eval()
def score(net,TE):
    o=[]
    for V,l,L in TE:
        with torch.no_grad(): p=np.zeros((H,H),np.float32); q=torch.sigmoid(net(torch.from_numpy(nz(V[None].astype(np.float32)))))[0].numpy()
        sm=cv2.GaussianBlur(q,(0,0),.75); sb=np.sort(sm[l==0]); rk=lambda k,y,x: px.rank_in(sb,sm[y:y+k.shape[0],x:x+k.shape[1]][k]).mean(); r=np.random.default_rng(5)
        for k,(y,x),_ in L:
            n=[]
            for _t in range(300):
                a,b=y+int(r.integers(-40,41)),x+int(r.integers(-40,41))
                if a<0 or b<0 or a+k.shape[0]>H or b+k.shape[1]>H or not (l[a:a+k.shape[0],b:b+k.shape[1]][k]==0).all(): continue
                n.append(rk(k,a,b)); 
                if len(n)==3: break
            if n: o.append(rk(k,y,x)-np.mean(n))
    return float(np.mean(o)),len(o)
if __name__=='__main__':
    ARMS=('pub','none','paint','twin','host','real'); KP,KF=int(os.environ.get('KP','900')),int(os.environ.get('KF','400')); out=[]
    for s in map(int,sys.argv[1:]):
        r=np.random.default_rng([77,s]); W=([window(r,'A') for _ in range(40)],[window(r,'B') for _ in range(40)],[bare(r,'B') for _ in range(40)]); TE=[window(np.random.default_rng([99,i]),'B') for i in range(25)]; torch.manual_seed(s); t=time.time()
        n0=train(px.build_net(CH),'pub',1000+s,KP,W); sd={k:v.clone() for k,v in n0.state_dict().items()}; print(f'world {s}: start reader on B {score(n0,TE)[0]:+.4f} ({time.time()-t:.0f} s)',flush=True); R={}
        for a in ARMS: n=px.build_net(CH); n.load_state_dict(sd); R[a],m=score(train(n,a,s,KF,W),TE); print(f'  {a:6s} {R[a]:+.4f}  minus pub {R[a]-R["pub"]:+.4f}  ({m} letters, {time.time()-t:.0f} s)',flush=True)
        json.dump(R,open(f't8_{os.environ.get("TAG","a")}_{s}.json','w'))

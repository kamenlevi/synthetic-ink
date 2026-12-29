"""shape11.py : PAINTER 11, step 2: the ORDER in ink's pattern, beyond strengths and links. A bank of random filters (3 to 11 px wide, through all 17 layers, drawn by lot, evened out so that each answers real ink equally strongly) asks a pattern; how often filters answer TOGETHER (the products of their positive answers, averaged over the ink) is the pattern's order. A new pattern, begun from noise, is moved until its order is that of the wanted kind of ink. The filters know nothing of ink or letters and no reader takes part.
 shape11.py filters : draws and evens out the bank from pooled ink of the teaching bank -> PAINTER11/filters_S.npy"""
import os,sys; os.environ.setdefault('OMP_NUM_THREADS','1'); os.environ.setdefault('VECLIB_MAXIMUM_THREADS','1'); sys.path[:0]=['LABS/painter11']; import paint11 as PA,numpy as np,cv2; f4=np.float32; ST=PA.ST; SC=(3,5,7,11); NF=(64,96,96,96); Z0,SIG=PA.Z0,PA.SIG
def fine(ST_,k):
    """crop k flat on its face, its fine pattern and its ink"""
    i=int(ST_.z['row'][k]); X=np.asarray(ST_.V[i]); R=np.asarray(ST_.R[i]); f=ST_.f[i]; full=(X>0).all(0)&(f>1); ff=PA.HO.full(np.where(full,f,0),full,5.); F=PA.S_.slid(np.where(full[None],X,X.mean((1,2),keepdims=True)).astype(f4),(Z0-ff).astype(f4)); ink=(cv2.morphologyEx((R==1).astype(np.uint8),cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))>0)&full; return F-np.stack([PA.G(a,SIG) for a in F]),ink,(R==2)&full
def cuts(F,m,n,step,most,r): ok=cv2.boxFilter(m.astype(f4),-1,(n,n),anchor=(0,0),normalize=True,borderType=cv2.BORDER_CONSTANT)[:160-n+1,:160-n+1]>.985; at=np.argwhere(ok[::step,::step])*step; at=at[r.permutation(len(at))[:most]]; return np.stack([F[:,y:y+n,x:x+n] for y,x in at]) if len(at) else np.zeros((0,17,n,n),f4)
def make_filters():
    S=PA.Styles(); r=np.random.default_rng(12); C={}; nw=0
    for s in SC: C[s]=[np.zeros((17*s*s,17*s*s),np.float64),0]
    for k in r.permutation(len(S.at))[:260]:
        F,ink,_=fine(S,int(k)); F=F/F[:,ink].std()
        for s in SC: p=cuts(F,ink,s,1,170 if s<11 else 110,r).reshape(-1,17*s*s).astype(np.float64); C[s][0]+=p.T@p; C[s][1]+=len(p)
    for s,n in zip(SC,NF): c=C[s][0]/C[s][1]; w,U=np.linalg.eigh(c); w=np.maximum(w,w.max()*2e-4); g=r.normal(size=(n,17*s*s)); g/=np.linalg.norm(g,axis=1,keepdims=True); W=(g@(U/np.sqrt(w))@U.T).astype(f4); np.save(f'{ST}filters_{s}.npy',W.reshape(n,17,s,s)); print('filters',s,'px:',n,'from',C[s][1],'bits of ink',flush=True)
class Order:
    def __init__(s): import torch,torch.nn.functional as F; torch.set_num_threads(1); s.t,s.F=torch,F; s.W=[torch.from_numpy(np.load(f'{ST}filters_{a}.npy')) for a in SC]; s.c={}
    def order(s,x):
        """x [n, 17, h, w] of unit strength -> per filter size the mean products of the positive answers"""
        o=[]
        for W in s.W: a=s.F.relu(s.F.conv2d(x,W,stride=1 if W.shape[-1]<7 else 2)); a=a.permute(1,0,2,3).reshape(W.shape[0],-1); o.append(a@a.T/a.shape[1])
        return o
    def wanted(s,ST_,k,bare=False):
        if (k,bare) not in s.c:
            F,ink,b=fine(ST_,k); m=b if bare else ink; sd=float(F[:,m].std()); r=np.random.default_rng(k); p=None
            for n in (40,32,24,18):
                p=cuts(F/sd,m,n,4,40,r)
                if len(p)>=12: break
            with s.t.no_grad(): s.c[k,bare]=(s.order(s.t.from_numpy(p.astype(f4))),sd,len(p),n)
        return s.c[k,bare]
    def draw(s,T0,want,steps=60,lr=.12):
        """T0 [17, h, w] of unit strength is moved until its order is the wanted one"""
        x=s.t.from_numpy(T0[None].astype(f4)).clone().requires_grad_(True); o=s.t.optim.Adam([x],lr=lr); den=[(w*w).mean() for w in want]; first=None
        for k in range(steps):
            l=sum(((a-w)**2).mean()/d for a,w,d in zip(s.order(x),want,den)); o.zero_grad(); l.backward(); o.step(); first=float(l) if first is None else first
            for g in o.param_groups: g['lr']=lr*.5*(1+np.cos(np.pi*(k+1)/steps))
        return x.detach().numpy()[0],first,float(l)
def means(part,of,roll='0139',n=150):
    """the order of ink less that of the bare papyrus right beside it, averaged over n crops of a roll (between two crops the order differs more than between ink and bare, so only the mean difference says what ink is)"""
    S=PA.Styles([roll]); O=Order(); r=np.random.default_rng(3); ks=[int(k) for k in r.permutation(S.ok)[:n]][part::of]; A=None
    for k in ks:
        i,b=O.wanted(S,k,False)[0],O.wanted(S,k,True)[0]; O.c.clear(); d=[np.stack([a.numpy(),c.numpy()]) for a,c in zip(i,b)]; A=d if A is None else [x+y for x,y in zip(A,d)]
    np.savez(f'{ST}order_{roll}_{part}.npz',n=len(ks),**{f's{q}':a for q,a in zip(SC,A)}); print('order measured on',len(ks),'crops',flush=True)
if __name__=='__main__' and sys.argv[1:]==['filters']: make_filters()
if __name__=='__main__' and sys.argv[1:2]==['means']: means(int(sys.argv[2]),int(sys.argv[3]),*(sys.argv[4:5]))

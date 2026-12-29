"""numnet.py: reader 3, a small net on the same 42 numbers with their surroundings: 5 x 5 cells (.75 mm) x 42 numbers -> 48 -> 48 -> 1 (about 53,000 weights). Lessons as for the linear rule: real ink against bare cells, or calculated ink against its bare twins and bare cells."""
import numpy as np,torch,torch.nn as nn,torch.nn.functional as F
torch.set_num_threads(1); R=2
def around(Z,ok,sel):
    """[n, 25*42] numbers of the 5 x 5 cells round each selected cell (closed cells 0)"""
    P=np.pad(np.where(ok[...,None],Z,0),((R,R),(R,R),(0,0))); y,x=np.nonzero(sel); return np.concatenate([P[y+a,x+b] for a in range(5) for b in range(5)],1).astype(np.float32)
class N(nn.Module):
    def __init__(s,k=1050,h=48): super().__init__(); s.a,s.b,s.c=nn.Linear(k,h),nn.Linear(h,h),nn.Linear(h,1); s.d=nn.Dropout(.3)
    def forward(s,x): return s.c(s.d(F.silu(s.b(s.d(F.silu(s.a(s.d(x))))))))[:,0]
def teach(P,Q,seed=0,ep=12,lr=1e-3,bs=256):
    """P inked, Q bare (balanced by lot every round) -> net"""
    torch.manual_seed(seed); r=np.random.default_rng(seed); n=N(); o=torch.optim.AdamW(n.parameters(),lr=lr,weight_decay=.1); k=len(P)
    for e in range(ep):
        a,b=r.permutation(k),r.permutation(len(Q))[:k] if len(Q)>=k else r.integers(0,len(Q),k)
        for g in o.param_groups: g['lr']=lr*(1-e/ep)
        for i in range(0,k-bs//2+1,bs//2): x=torch.from_numpy(np.concatenate([P[a[i:i+bs//2]],Q[b[i:i+bs//2]]])); y=torch.zeros(len(x)); y[:min(bs//2,k-i)]=1; l=F.binary_cross_entropy_with_logits(n(x),y); o.zero_grad(); l.backward(); o.step()
    return n.eval()
def say(n,X):
    with torch.inference_mode(): return n(torch.from_numpy(X)).numpy()

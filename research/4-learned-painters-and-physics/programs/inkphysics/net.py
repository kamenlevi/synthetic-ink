"""net.py: a small net as second reader (about 90,000 weights), processor only. Input 17 layers of 128 px, each crop brought to mean 0, spread 1 as a whole; out: one number a cell of 16 px.
 lessons:  real   crops round real ink of the open half (ink cells 1, bare cells 0)
           calc   crops of bare papyrus with calculated ink (1) AND the same crops without it (0)
 train(NAME, arrays) -> weights; read(weights, window) -> 64 x 64 cells."""
import sys,os,time,json; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import numpy as np,torch,torch.nn as nn,torch.nn.functional as F
torch.set_num_threads(int(os.environ.get('NT','1')))
class Net(nn.Module):
    def __init__(s,w=32):
        super().__init__(); c=lambda a,b:nn.Sequential(nn.Conv2d(a,b,3,padding=1),nn.GroupNorm(4,b),nn.SiLU()); s.a=nn.Sequential(c(17,w),c(w,w)); s.b=nn.Sequential(c(w,2*w),c(2*w,2*w)); s.c=nn.Sequential(c(2*w,2*w)); s.d=nn.Conv2d(2*w,1,1)
    def forward(s,x): x=F.avg_pool2d(x,2); x=F.avg_pool2d(s.a(x),2); x=F.avg_pool2d(s.b(x),2); x=F.avg_pool2d(s.c(x),2); return s.d(x)[:,0]
def norm(x): m=x.mean((1,2,3),keepdim=True); return (x-m)/(x.std((1,2,3),keepdim=True)+1e-3)
def aug(x,y,m,r):
    if r.random()<.5: x,y,m=x.flip(-1),y.flip(-1),m.flip(-1)
    if r.random()<.5: x,y,m=x.flip(-2),y.flip(-2),m.flip(-2)
    return x,y,m
def train(X,Y,Mk,seed=0,epochs=8,bs=16,lr=2e-3,pairs=None,log=''):
    """X uint8 [n,17,128,128]; Y, Mk float [n,8,8]. pairs: X is (stroke, twin, stroke, twin ..) and pairs stay together"""
    torch.manual_seed(seed); r=np.random.default_rng(seed); net=Net(); opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.02); g=2 if pairs else 1; n=len(X)//g; steps=epochs*(n//(bs//g)); sch=torch.optim.lr_scheduler.OneCycleLR(opt,lr,total_steps=steps,pct_start=.2); t=time.time(); L=[]
    for e in range(epochs):
        p=r.permutation(n)
        for b in range(n//(bs//g)):
            i=np.sort(p[b*(bs//g):(b+1)*(bs//g)]); i=np.concatenate([i*g+k for k in range(g)]); x=norm(torch.from_numpy(X[i].astype(np.float32))); y,m=torch.from_numpy(Y[i]),torch.from_numpy(Mk[i]).clone(); m[:,0]=m[:,-1]=0; m[:,:,0]=m[:,:,-1]=0; x,y,m=aug(x,y,m,r); z=net(x); w1=(m*y).sum().clamp(min=1); w0=(m*(1-y)).sum().clamp(min=1); l=F.binary_cross_entropy_with_logits(z,y,reduction='none'); loss=((l*m*y).sum()/w1+(l*m*(1-y)).sum()/w0)/2; opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(),1.); opt.step(); sch.step(); L.append(float(loss))
        print(log,'epoch',e,'loss %.4f'%np.mean(L[-(n//(bs//g)):]),f'{time.time()-t:.0f}s',flush=True)
    return net
def read(net,V,step=96):
    """V uint8 [17,1024,1024] -> 64 x 64 (tiles of 128, inner 96 used)"""
    out=np.zeros((64,64),np.float32); P=np.pad(V,((0,0),(16,112),(16,112)),mode='reflect'); T=[(y,x) for y in range(0,1024,step) for x in range(0,1024,step)]
    with torch.inference_mode():
        for a in range(0,len(T),16):
            x=norm(torch.from_numpy(np.stack([P[:,y:y+128,x:x+128] for y,x in T[a:a+16]]).astype(np.float32))); z=net(x)[:,1:7,1:7].numpy()
            for (y,x_),q in zip(T[a:a+16],z): h,w=min(6,64-y//16),min(6,64-x_//16); out[y//16:y//16+h,x_//16:x_//16+w]=q[:h,:w]
    return out
if __name__=='__main__':
    n=Net(); print('weights',sum(p.numel() for p in n.parameters())); X=np.random.default_rng(0).integers(0,255,(64,17,128,128),dtype=np.uint8); t=time.time(); Y=np.zeros((64,8,8),np.float32); Y[::2,2:5,2:5]=1; net=train(X,Y,np.ones_like(Y),epochs=2,bs=16); print('a crop learns in %.1f ms'%((time.time()-t)/128*1000)); t=time.time(); read(net,np.zeros((17,1024,1024),np.uint8)+9); print('a window is read in %.1f s'%(time.time()-t))

import os; os.environ['OMP_NUM_THREADS']='1'; os.environ['VECLIB_MAXIMUM_THREADS']='1'; import torch,torch.nn as nn,torch.nn.functional as F,time; torch.set_num_threads(1); torch.manual_seed(0)
print(torch.__version__,'mkldnn',torch.backends.mkldnn.is_available())
def shifts(x,w,b,d):
    B,C,H,W=x.shape; p=F.pad(x,(d,d,d,d)); X=torch.cat([p[:,:,i*d:i*d+H,j*d:j*d+W] for i in range(3) for j in range(3)],1)          # B, 9C, H, W
    return (w.permute(0,2,3,1).reshape(w.shape[0],-1)@X.permute(1,0,2,3).reshape(9*C,-1)).reshape(w.shape[0],B,H,W).permute(1,0,2,3)+b[None,:,None,None]
for d in (1,4):
    c=nn.Conv2d(32,32,3,padding=d,dilation=d); x=torch.randn(12,32,88,88,requires_grad=True)
    for nm,f in (('conv2d',lambda:c(x)),('conv2d channels_last',lambda:c(x.to(memory_format=torch.channels_last))),('shift+gemm',lambda:shifts(x,c.weight,c.bias,d))):
        t=time.process_time(); n=0
        while time.process_time()-t<1.2: y=f(); (y*y).sum().backward(); n+=1
        print(d,nm,round((time.process_time()-t)/n*1000,1),'ms forward and back; same',bool(torch.allclose(f(),c(x),atol=1e-4)))
g=nn.GroupNorm(4,32); x=torch.randn(12,32,88,88,requires_grad=True); t=time.process_time(); [(lambda y:(y*y).sum().backward())(F.silu(g(x))) for _ in range(10)]; print('norm + silu',round((time.process_time()-t)/10*1000,1),'ms')

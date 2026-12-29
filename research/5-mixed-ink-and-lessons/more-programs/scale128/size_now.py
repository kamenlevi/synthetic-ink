"""How big is today's reader, how far does a pixel see, what does a step cost? Made-up input only; no scroll data, no weights."""
import os
for k in ('OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS'): os.environ[k]='1'
import sys, time, importlib.util, types
F='LABS/first_painters/code'
sys.path.insert(0,F+'/proxy'); sys.path.insert(0,F+'/proxy4')
import px, stem3, torch
torch.set_num_threads(1)
a2=types.SimpleNamespace(NETS=dict(S=(24,48,72,96),L=(44,88,132,176)))
stem3.add(px,a2)
for n in ('HS','HL'):
    net=px.build_net(a2.NETS[n]); P=sum(p.numel() for p in net.parameters()); S=sum(p.numel() for p in net.stem.parameters())
    mac=[0]
    def hk(m,i,o): mac[0]+=m.weight[0].numel()*o[0].numel()/ (o.shape[1])*1 if False else m.weight[0].numel()*o[0].numel()
    hs=[m.register_forward_hook(hk) for m in net.modules() if isinstance(m,(torch.nn.Conv2d,torch.nn.Conv3d))]
    with torch.no_grad(): net.eval()(torch.zeros(1,17,128,128))
    [h.remove() for h in hs]
    x=torch.zeros(1,17,192,192,requires_grad=True); net.eval(); y=net(torch.randn(1,17,192,192).requires_grad_(True)) if False else None
    z=torch.randn(1,17,192,192,requires_grad=True); net(z)[0,96,96].backward(); g=z.grad.abs().sum((0,1)); yy,xx=torch.nonzero(g>0,as_tuple=True)
    print(n,'weights',P,'(3D first part',S,') GMAC a 128 crop',round(mac[0]/1e9,2),'a pixel sees rows',int(yy.min())-96,'to',int(yy.max())-96,flush=True)

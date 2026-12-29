"""random input only: seconds per forward / forward+backward of the HS reader on CPU"""
import sys,time; F='LABS/first_painters/code'; sys.path[:0]=[F+'/proxy',F+'/proxy2',F+'/proxy4']
import torch,px,a2,stem3; torch.set_num_threads(3); stem3.add(px,a2); m=px.build_net(a2.NETS['HS']); print('params',sum(p.numel() for p in m.parameters())); print(m.body.d,m.body.o)
x=torch.randn(16,17,128,128)
with torch.no_grad(): m.eval()(x); t=time.time(); m(x); print('forward 16 crops',round(time.time()-t,2))
m.train(); t=time.time(); m(x).mean().backward(); print('fwd+bwd 16 crops',round(time.time()-t,2))

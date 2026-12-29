"""multiply-adds per crop of the readers (CPU, shapes only, random input)"""
import sys, os; H = os.path.dirname(os.path.abspath(__file__)); C = os.path.dirname(H); R = os.path.dirname(C)
for p in (C, f'{R}/proxy2', f'{R}/proxy', f'{R}/cgen4', R): sys.path.insert(0, p)
import torch, torch.nn as nn, px, a2, stem3
stem3.add(px, a2); torch.set_num_threads(4)
for n in ('S', 'L', 'HS', 'HL'):
    m = px.build_net(a2.NETS[n]).eval(); T = dict(conv2=0, conv3=0, act=0)
    def hk(k, i, o, T=T):
        e = o[0].numel() * k.in_channels // k.groups
        for q in k.kernel_size: e *= q
        T['conv3' if isinstance(k, nn.Conv3d) else 'conv2'] += e; T['act'] += o.numel()
    for k in m.modules():
        if isinstance(k, (nn.Conv2d, nn.Conv3d)): k.register_forward_hook(hk)
    with torch.no_grad(): m(torch.zeros(1, 17, 160, 160))
    print(n, 'parameters', sum(p.numel() for p in m.parameters()), {k: round(v / 1e9, 2) for k, v in T.items()}, 'G')

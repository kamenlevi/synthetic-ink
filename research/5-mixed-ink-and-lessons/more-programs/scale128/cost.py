"""cost.py (lab scale128): multiply-adds a training step for each size of Reader128 (32 crops of 128 px, 4 groups, 8 reference crops each). Conv layers counted by hooks, attention and whitening by formula. Made-up input."""
import torch, sys; sys.path.insert(0, 'LABS/scale128/code'); torch.set_num_threads(1)
import reader128 as R, torch.nn as nn
def macs(m, x, f):
    t = [0]; hs = [q.register_forward_hook(lambda q, i, o: t.__setitem__(0, t[0] + o.numel() * q.weight[0].numel())) for q in m.modules() if isinstance(q, (nn.Conv2d, nn.Conv3d))]
    with torch.no_grad(): m.eval()(x, f)
    [h.remove() for h in hs]; return t[0]
x = torch.randn(4, 17, 64, 64); f = torch.randn(1, 2, 17, 64, 64); base = None          # 4 crops : 2 references = 32 : 16; scaled below
for n, k in (('today', {}), ('compare', dict(refs=True)), ('x2', dict(width=2, deep=1, norm='gn', refs=True)), ('x4', dict(width=4, deep=2, norm='gn', refs=True)), ('x8', dict(width=8, deep=2, norm='gn', refs=True)), ('x4 no refs', dict(width=4, deep=2, norm='gn'))):
    m = R.Reader128(**k); g = macs(m, x, f) * 4 / 1e9; base = base or g; print(f'{n:11s} {R.size(m)/1e6:6.2f} M weights   {g/4:6.2f} GMAC a crop incl. its share of references   {g/base:5.1f} x today', flush=True)

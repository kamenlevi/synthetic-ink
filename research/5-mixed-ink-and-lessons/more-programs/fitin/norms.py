"""lab fitin: which norm layers does each reader have? Counts only, no scroll data."""
import sys, os, collections
LB = 'LABS/'; sys.path[:0] = [f'{LB}/scrolls/code/copied', f'{LB}/scale128/code']; sys.dont_write_bytecode = True
import dir0500_small as Z, seen576 as S
SN, px, a2, torch = S.ready(); net = px.build_net(a2.NETS['HS'])
f = [l.split() for l in open(f'{LB}/scrolls/out/NEVER_NETS.txt')][0]; assert Z.md5(f[2]) == f[3]
net.load_state_dict(torch.load(f[2], map_location='cpu', weights_only=True))
for n, m in net.named_modules():
    if 'Norm' in type(m).__name__: print(n, m)
print(collections.Counter(type(m).__name__ for m in net.modules()))

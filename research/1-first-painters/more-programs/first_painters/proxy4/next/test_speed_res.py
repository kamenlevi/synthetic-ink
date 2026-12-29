""""""
import os, re, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import torch, screen_res as R; cg5, px, a2, run = R.A.frozen(); R.add(px, a2)
s = open(f'{H}/speed_res.py').read(); g = dict(__name__='x'); exec(s[:s.index("def child(")], g); P = lambda m: sum(p.numel() for p in m.parameters())
for k, net in (('N', a2.NETS['S']), ('U', a2.NETS['S2x']), ('W64', a2.NETS['WIDE'])) + tuple((k, v) for k, v in g['WIDE'].items() if k != 'W64'):
    torch.manual_seed(3); a = g['readers'](k).eval(); b = px.build_net(net).eval(); assert P(a) == P(b) and [x.shape for x in a.state_dict().values()] == [x.shape for x in b.state_dict().values()], k
    b.load_state_dict(dict(zip(b.state_dict(), a.state_dict().values()))); x = torch.randn(2, 17, 64, 64)
    with torch.no_grad(): e = float((a(x) - b(x)).abs().max())
    print(k, net, 'parameters', P(a), 'same network: True; largest output difference', e); assert e == 0, k

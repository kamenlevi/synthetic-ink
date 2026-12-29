"""coverage of the judge's intervals when nothing is planted: 60 made-up worlds, paired and unpaired, places with their own look"""
import sys; sys.argv = ['x', 'cal', 'MOCK']; sys.path.insert(0, 'LABS/fine/code'); import judge2 as J, numpy as np
mp = mu = mw = 0; W = 60
for w in range(W):
    g = np.random.default_rng(7000 + w); n = 320; pl = np.array([f'w{w}p{i // 4}' for i in range(n)]); P = np.repeat(g.normal(0, .7, (80, 1, 200)), 4, 0); X = P + g.normal(0, .7, (n, 1, 200)) + g.normal(0, .5, (n, 8, 200)); J.X = {'ALL': X}; J.place = pl; J.N = {'ALL': np.arange(n)}
    o = J.duel('letter', 'near', nb=200, nswap=12); mp += not o['auc'][1] <= .5 <= o['auc'][2]; mw += not o['pair'][1] <= .5 <= o['pair'][2]; m = g.random(n) < .5; o = J.duel('letter', 'letter', ia=np.flatnonzero(m), ib=np.flatnonzero(~m), nb=200, nswap=12); mu += not o['auc'][1] <= .5 <= o['auc'][2]
print(f'false alarms in {W} null worlds (3 expected): paired AUC {mp}, paired share {mw}, unpaired AUC {mu}')

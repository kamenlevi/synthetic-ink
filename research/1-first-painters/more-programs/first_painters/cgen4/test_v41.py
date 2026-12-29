"""Solver and adapter test on SMOKE weights, CPU. 1) midpoint 16 is closer to a 1024-step reference than euler 32 (same 32 network calls). 2) gen_cgen4_v3 with solver euler == gen_cgen4_v2 byte for byte (ink, blank);
"""
import sys, os, json; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, torch, cg4_v41 as c, gen_cgen4_v2 as g2, gen_cgen4_v3 as g3; from scipy import ndimage as ndi
torch.set_num_threads(6); torch.use_deterministic_algorithms(True); S = g2._S; n, _ = c.load(f'{S}/data/cgen4/smoke/f0/final.pt'); P = c.Pack(f'{S}/data/cgen4/pack_v1', 1, 6); J = []; i = 0
while len(J) < 3: d = P.pos(np.random.default_rng([78, i]), r=8, mode='own'); i += 1; J += [d] if d else []
k = [[d[q] for d in J] for q in ('x', 'M', 'T')] + [[0, 1, 2]]; f = lambda s, N: [v[:, d['M']].astype(float) for v, d in zip(c.generate(n, *k, steps=N, solver=s, paps=[d['pap'] for d in J]), J)]; ref = f('euler', 1024); r = lambda a: round(float(np.sqrt(np.mean([((p - q) ** 2).mean() for p, q in zip(a, ref)]))), 3)
e, m = f('euler', 32), f('midpoint', 16); sd = lambda a: round(float(np.mean([q.std(1).mean() for q in a])), 3); print('rms grey vs euler 1024: euler 32', r(e), '| midpoint 16', r(m), '| sd in the hidden region: euler 32', sd(e), 'midpoint 16', sd(m), 'euler 1024', sd(ref)); assert r(m) < r(e)
W = sorted(g2.registry()['by_sv_md5'].values(), key=lambda q: q['win'])
for kind, w in (('strict_ink', 3), ('strict_blank', 110)):
    C = dict(json.load(open(f'{S}/data/cgen4/adapter_dry/DRY_{kind}.json')), cache_dir=None, flow_steps=4); E = dict(C, solver='euler'); d = f"{S}/data/d1merged2/{W[w]['win']}"; sv, t, pap = (np.load(f'{d}/{q}.npy') for q in ('sv', 'truth', 'pap')); allow = (t <= 64) & ~(ndi.distance_transform_edt(~(t >= 64)) < 8) & pap.astype(bool); sig = json.load(open(C['sig']))
    o = [g.plant(sv, allow, g.Bank(C['bank']), g.public_variant(q), np.random.default_rng(5), sig, n=4) for g, q in ((g2, C), (g3, E), (g3, dict(C, solver='midpoint')))]; assert len(o[0][2]) and np.array_equal(o[0][0], o[1][0]) and np.array_equal(o[0][1], o[1][1]) and [u['gen_seed'] for u in o[0][2]] == [u['gen_seed'] for u in o[2][2]]; assert not np.array_equal(o[1][0], o[2][0])
    assert len({g3.cfg_md5(E), g3.cfg_md5(dict(C, solver='midpoint')), g3.cfg_md5(dict(C, solver='midpoint', flow_steps=16))}) == 3; print(kind, 'units', len(o[0][2]), 'adapter euler == v2: True; midpoint differs; solver in the config md5')
print('TEST_V41 PASS')

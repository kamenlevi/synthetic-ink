"""made-up input only, for analyze.py's logic: true ink peak at z = surf_true + 1 (shape .05/.10/.11/.07 at +0..+3); E3 = surf_true + noise .5, E2 pulled toward ink, E1 noise 3.5; label offset planted (0, -2) on isolated letters; NEAR placebo flat"""
import json, numpy as np
rng = np.random.default_rng(1); S8 = [(dy, dx) for dy in range(-8, 9) for dx in range(-8, 9)]; PL = [(2, 2), (-2, -2), (1, -1)]; L = []
def surf(off, amp, n):
    v = np.array([amp * np.exp(-((dy - off[0]) ** 2 + (dx - off[1]) ** 2) / 8.) for dy, dx in S8]); return (v + rng.normal(0, n, len(S8))).tolist()
for i in range(400):
    pl = f'P{i % 30}'; st = rng.uniform(4, 10); iso = bool(i % 3); zz = np.arange(17); prof = np.zeros(17)
    for o, a in zip(range(4), (.05, .10, .11, .07)): prof[np.clip(int(round(st)) + o, 0, 16)] += a
    prof += rng.normal(0, .05, 17); inkz = st + 1.5
    o = dict(place=pl, iso=iso, prof=prof.tolist(), prof_mn=prof.tolist(), E1=st + rng.normal(0, 3.5), E5=st + rng.normal(0, 3.6), E2=.5 * st + .5 * inkz + rng.normal(0, .8), E4=st + rng.normal(0, 1.2), E3=st + rng.normal(0, .5))
    o.update(E1b=st + rng.normal(0, 3.5), E5b=st + rng.normal(0, 3.6), E2b=st + rng.normal(0, .8), E4b=st + rng.normal(0, 1.2))
    off = (0, -2) if iso else (0, 0); o['sf'] = surf(off, 1., .3); o['sf_raw'] = o['sf']; o['sfp'] = [surf((off[0] + p[0], off[1] + p[1]), 1., .3) for p in PL]; o['sf_pl'] = surf((0, 0), 0., .3); L.append(o)
json.dump(dict(code='FAKE', S8=S8, plants=PL, real=L, real_drop={}), open('LABS/depth/dry/FAKE.json', 'w'))

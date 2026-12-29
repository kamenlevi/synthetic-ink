"""
N2 - N1 = noise .05 only (flat placebo); E2/E3/E4 = s + noise .5. Expected: sum -6..-2 ~ +.15, placebo ~ 0 -> PLATEAU SHOWN; P1 rise .150."""
import json, sys, numpy as np
PLAT = float(sys.argv[1]) if len(sys.argv) > 1 else .03; OUTF = sys.argv[2] if len(sys.argv) > 2 else 'LABS/plateau/dry/FAKE.json'
rng = np.random.default_rng(7); L = []
for i in range(400):
    s = rng.uniform(6, 10); r = int(round(s)); prof = rng.normal(0, .05, 17)
    for o, a in zip(range(-1, 3), (.05, .07, .08, .07)): prof[r + o] += a
    for o in range(-6, -1):
        if 0 <= r + o < 17: prof[r + o] += PLAT
    d21 = rng.normal(0, .05, 17); prof_mn = prof - .5 * d21          # so 2 * (prof - prof_mn) = d21
    L.append(dict(place=f'P{i % 30}', n_near=2, iso=bool(i % 2), prof=prof.tolist(), prof_mn=prof_mn.tolist(), E1=s, E5=s, E2=s + rng.normal(0, .5), E3=s + rng.normal(0, .5), E4=s + rng.normal(0, .5), E1b=s, E5b=s, E2b=s, E4b=s, sf=rng.normal(0, 1, 289).tolist(), sf_raw=rng.normal(0, 1, 289).tolist(), sfp=rng.normal(0, 1, (3, 289)).tolist(), sf_pl=rng.normal(0, 1, 289).tolist()))
S8 = [(dy, dx) for dy in range(-8, 9) for dx in range(-8, 9)]
json.dump(dict(code='FAKE', S8=S8, plants=[(2, 2), (-2, -2), (1, -1)], real=L, real_drop={}), open(OUTF, 'w'))

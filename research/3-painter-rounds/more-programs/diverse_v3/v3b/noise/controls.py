""""""
import sys, json, os, glob, subprocess; H = 'LABS/diverse_v3/v3b'; sys.path.insert(0, H); import nd_noise as N, numpy as np
s = sys.argv[1]; O3 = f'{H}/../out'; half = dict(A='P4B', B='P4A')[s]
nul = [f'NULL_{s}_b0', f'NULL_{s}_b1', f'NULL_{s}_b2', f'V3C_{s}_v2c2off']; vf = lambda t: f'{H}/null/VIEWS_{t}.json' if t.startswith('NULL') else f'{H}/out/VIEWS_{t}.json'; ok = []
for i in nul:
    for j in nul:
        if i != j: R = N.check(f'{H}/null/ND_{j}_vs_{i}.json', vf(i), vf(j), paired=False); ok.append(not any(c for *_, c in R)); print('NULL', s, i, '->', j, 'pass' if ok[-1] else 'FLAG', [(a, p) for a, p, c in R if c], '| softened', [(a, p) for a, p, c in R if not c], flush=True)
print(f'NULL {s}: v2 as its own candidate passes {np.mean(ok):.2f} of {len(ok)}')
for f in sorted(glob.glob(f'{O3}/ND_*_{s}_*_vs_*.json')) + [f'{H}/out/ND_V3C_{s}_shF_vs_V3C_{s}_v2c2off.json']:
    J = json.load(open(f)); a, b = J['v2']['tag'], J['v3']['tag']; g = lambda t: f'{H}/../../diverse/out/VIEWS_{s}2off.json' if t.startswith('FRv2') else (f'{H}/out/VIEWS_{t}.json' if t == f'V3C_{s}_shF' or t == f'V3C_{s}_v2c2off' else f'{O3}/VIEWS_{t}.json')
    if not (os.path.exists(g(a)) and os.path.exists(g(b))): print('CAND', b, 'views missing', a if not os.path.exists(g(a)) else b); continue
    R = N.check(f, g(a), g(b)); print('CAND', b, 'pass' if not any(c for *_, c in R) else 'FLAG', [(x, p) for x, p, c in R if c], '| softened', [(x, p) for x, p, c in R if not c], flush=True)

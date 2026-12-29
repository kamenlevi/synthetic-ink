""""""
import json, sys, collections, numpy as np
R = 'LABS/first_painters/logs/surf_check_'; eff = lambda x: 1 / sum((c / len(x)) ** 2 for c in collections.Counter(x).values())
B = json.load(open(R + 'base.json'))['rows']; s = lambda r: sum(x['lo_none'] + x['hi_none'] for x in r) / sum(x['n'] for x in r); rng = np.random.default_rng(0)
for f in sys.argv[1:]:
    J = json.load(open(R + f + '.json')); print('##', f, 'crop md5', J['crop_bytes_md5'][:8], 'placements', J['n_placements'])
    for st in ('faint', 'mid', 'strong', 'all'):
        r, b = [[x for x in q if st in ('all', x['st'])] for q in (J['rows'], B)]; W = sorted({x['win'] for x in r + b}); g = lambda q: {w: [x for x in q if x['win'] == w] for w in W}; A_, B_ = g(r), g(b); v = []
        for _ in range(1000):
            k = rng.choice(W, len(W)); p, q = [x for w in k for x in A_[w]], [x for w in k for x in B_[w]]
            if p and q: v.append(s(p) / max(s(q), 1e-9))
        u = list({x['uid']: x for x in r}.values()); src = [x['src'] for x in u]; t = ''
        if 'y0' in u[0]: tl = [(x['win'], (x['y0'] + x['h'] // 2) // 128, (x['x0'] + x['w'] // 2) // 128) for x in u]; t = f'| tiles(128) distinct {len(set(tl))} eff {eff(tl):.0f}'
        print(f"  {st:6s} crops {len(r)} units {len(u)} LO {sum(x['lo_none'] for x in r) / sum(x['n'] for x in r):.4f} HI {sum(x['hi_none'] for x in r) / sum(x['n'] for x in r):.4f} sum {s(r):.4f} ratio {s(r) / s(b):.2f} CI {np.percentile(v, [2.5, 97.5]).round(2)} rms {np.mean([x['rmsD'] for x in r]):.1f} | comps {len(set(src))} eff {eff(src):.0f} | wins {len({x['win'] for x in u})} eff {eff([x['win'] for x in u]):.0f} {t}")

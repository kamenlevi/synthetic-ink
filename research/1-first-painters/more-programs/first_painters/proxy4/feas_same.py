""""""
import os, sys, json, collections; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import numpy as np, a3data as A, items3; cg5 = items3.cg5
TR = int(sys.argv[1]) if len(sys.argv) > 1 else 1500; PK = f'{A.S}/data/cgen5/pack'; SP = json.load(open(f'{A.GROUND}/full255/SPLIT3.json')); Q = {0: 0, 1: 0}
for f in (0, 1):
    P = cg5.Pack(PK, f, 'train')
    for c in (f'{f}A', f'{f}B'):
        q = SP['cells'][c]; ok = np.isin(P.names, q['train']); N = collections.Counter(); pl = collections.defaultdict(set)
        for j in range(len(P.comps)):
            w = int(P.comps[j, 0]); sc = P.w[w]['sample'][-4:]
            if not ok[w] or sc not in ('0139', '0814'): continue
            k = (sc, str(P.st[j])); N[k, 'letters'] += 1; r = np.random.default_rng([20261218, j]); d = P.pos(r, comp=j, r=cg5.R_APPLY, mode='own')
            if d is None: continue
            sib = [i for i in range(P.N) if P.segs[i] == d['seg'] and i != w and P.pw[i] > 0 and ok[i]]; hit = None
            for i in [w, *r.permutation(sib).tolist()]:
                if (hit := P.blank_for(d['M'], r, TR, win=int(i))): break
            if hit is None: continue
            N[k, 'usable'] += 1; N[k, 'own window'] += hit[0] == w; pl[sc].add(P.unit[w])
        print(c, {f'{s} {b}': (N[(s, b), 'letters'], N[(s, b), 'usable'], N[(s, b), 'own window']) for s in ('0139', '0814') for b in cg5.BINS}, '(letters, usable, spot in own window) | usable by class', [sum(N[(s, b), 'usable'] for s in ('0139', '0814')) for b in cg5.BINS], '| places', {s: len(v) for s, v in pl.items()}, flush=True)

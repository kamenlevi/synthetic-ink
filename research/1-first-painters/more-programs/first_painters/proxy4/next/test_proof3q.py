""""""
import json, os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, proof3d as P, proof3q as Q3, test_word91 as T
pf, d, sl, tmp = sys.argv[1:5]; nr = int(sys.argv[5]) if len(sys.argv) > 5 else 4000; S = T.measured(d, sl); Q = np.load(pf); st = Q['set'].tolist(); pl = sorted(set(Q['comp'].tolist())); gi = np.array([pl.index(c) for c in Q['comp']]); C = ('0B', '1A', '1B'); n = {c: np.bincount(gi[[c in P.READS[s] for s in st]], minlength=len(pl)).astype(float) for c in C}; N = np.max(list(n.values()), 0); k = N > 0; N = N[k][:, None]; n = {c: v[k] for c, v in n.items()}; K = int(k.sum()); g = np.random.default_rng(93)
for mu in (0., .02, .04):
    for kind in ('normal', 'heavy-tailed') if mu == 0 else ('normal',):
        h = lo = 0
        for _ in range(nr): a = S['place'] * (g.normal(0, 1, K) if kind == 'normal' else g.standard_t(3, K) / 3 ** .5); l = g.normal(0, S['letter'], K) / np.sqrt(N[:, 0]); D = {c: np.where(m > 0, mu + a + l + g.normal(0, S['rest'], (4, K)) / np.sqrt(np.maximum(m, 1)) + g.normal(0, max(S['seed'], .005), (4, 1)), np.nan)[:, :, None] for c, m in n.items()}; z = P.est(N, D, nb=1000); h += z[0] - z[1] > 0; lo += z[0] + z[1] < 0
        print(f'true gain {mu:+.2f}, {kind} places: FINDS IT {h / nr:.2%}, BELOW CHANCE {lo / nr:.2%} of {nr}', flush=True)
def files(name, arm, cells, gain):
    o = f'{tmp}/{name}'; os.makedirs(o, exist_ok=True); W = {}; a = g.normal(0, .03, len(pl))
    for c in cells:
        mine = np.array([i for i, s in enumerate(st) if c in P.READS[s]])
        for s in range(1, 5):
            m = f'T3__{arm}__{c}__s{s}'; W[m] = m; X = g.normal(0, .05, (len(P.VER), len(mine))); X[P.VER.index('tgtink')] += gain + a[gi[mine]]; np.savez(f'{o}/PROOF__{m}.npz', X=X, letter=mine, b=Q['rows'][mine, 1], comp=Q['comp'][mine], set=Q['set'][mine], same=Q['rows'][mine, 3] == Q['rows'][mine, 9], meta=json.dumps(dict(run=m, weights=m, pairs='x', scorer=P.A.md5f(P.__file__), dry=True)))
    json.dump(dict(weights=W, arm=arm, dry=True), open(f'{tmp}/{name}.json', 'w')); return o, f'{tmp}/{name}.json'
r1, r0, p1, p0 = files('r1', 'RP', ('0B', '1B'), .08), files('r0', 'RP', ('0B', '1B'), 0.), files('p1', 'XS', C, .05), files('p0', 'XS', C, 0.)
def go(r, p, n):
    try: Q3.main(*r, *p, f'{tmp}/{n}.json'); return json.load(open(f'{tmp}/{n}.json'))['word']
    except SystemExit as e: return f'stopped: {e}'
a = go(r1, p1, 'A'); b = go(r1, p0, 'B'); c = go(r0, p1, 'C'); d2 = go(r1, p1, 'A'); print('\n'.join(['', 'ink in both: ' + a[:60], 'paint readers blind: ' + b[:60], 'real-ink readers blind: ' + c[:90], 'second reading: ' + d2[:80]])); assert a.startswith('FINDS IT') and not b.startswith('FINDS') and c.startswith('stopped') and d2.startswith('stopped') and not os.path.exists(f'{tmp}/C.json'); print('ALL OK')

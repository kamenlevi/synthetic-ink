"""factor.py SIDE: report-only, asked by the judge 22:00:35: min / median / max of the ladder's contrast factor f (host window scale / donor window scale) on 400 pairs of SPENT draws (k 100000-100199); the same draws give all three candidates the same f, checked on 30 pairs.
Second: where r4prof's layer mean over K misses r4real's by > 1 grey level, how many px of that layer inside K are cut at 0 or 255."""
import sys, os, json, hashlib, numpy as np; s = sys.argv[1]; T = os.path.dirname(os.path.abspath(__file__)); H = os.path.dirname(T); sys.path.insert(0, H); a = sys.argv; sys.argv = a[:1]; import dv_measure as DM; sys.argv = a; N = DM.dv
hashlib.md5(open(N.__file__, 'rb').read()).hexdigest() == '1ab376b97003ca50993a651fc750c61c' or sys.exit('dv.py md5')
dl = lambda n: json.load(open(f'{H}/dials/DIALS_{s}_{n}.json'))['dials']; P = DM.Painter(s, f'{H}/dials/DIALS_{s}_r4parent.json'); D0 = N.Donors; keep = {}; F = []
def memo(pool, spec, MIN): keep.setdefault('d', None); keep['d'] = keep['d'] or D0(pool, spec, MIN); keep['d'].ink = spec['ink']; return keep['d']
p0 = D0.pair
def pair(o, B, box, w, its, KK, st): r = p0(o, B, box, w, its, KK, st); r is None or F.extend((round(float(st[w][1]) / float(st[o.L[i][0]][1]), 6), int(w), int(o.L[i][0])) for i in its); return r
D0.pair = pair; N.Donors = memo
def run(n, K): F.clear(); N.install(P.pool, P.ink, P.px, P.X15, dict(N.OFF, **{q: v for q, v in dl(n).items() if q in N.OFF})); E = [P.pair(k, j) for k in range(100000, 100000 + K) for j in (0, 1)]; return E, list(F)
E = {}; G = {}
for n in ('r4sham', 'r4prof', 'r4real'): E[n], G[n] = run(n, 15)
print(s, 'same f in all three on 30 pairs:', G['r4sham'] == G['r4prof'] == G['r4real'], len(G['r4real'])); big = []; tot = 0
for y, z in zip(E['r4prof'], E['r4real']):
    for K, u in ((np.asarray(z['Ka'], bool), 'ua'), (np.asarray(z['Kb'], bool), 'ub')):
        p, r = (np.asarray(e[u])[:, K].astype(float) for e in (y, z)); g = p.mean(1) - r.mean(1); tot += len(g); big += [(round(float(g[l]), 2), l, round(float(((p[l] <= 0) | (p[l] >= 255)).mean()), 3), round(float(((r[l] <= 0) | (r[l] >= 255)).mean()), 3)) for l in range(len(g)) if abs(g[l]) > 1]
print(s, f'layers with |r4prof - r4real| > 1 grey: {len(big)} of {tot}; (gap, layer, share of px cut in r4prof, in r4real):', big[:25], flush=True)
_, f = run('r4sham', 200); v = np.array([q[0] for q in f]); print(s, f'f over {len(v)} letters: min {v.min():.3f} median {np.median(v):.3f} max {v.max():.3f}; 5-95 % {np.percentile(v, 5):.3f} to {np.percentile(v, 95):.3f}; share outside .5-2 {((v < .5) | (v > 2)).mean():.3f}'); print(s, 'DONE')

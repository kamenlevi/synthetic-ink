"""Why is the darkest 1 % of painted voxels too dark? TRAIN windows only (pack_v1, D1), no checkpoint, no generator output, no judge. CPU.
Per hidden spot (blank halo spots and ink spots in place, r = 8): the real residual r = ((x - med) / iqr - F) / RS inside M, against a Gaussian with the SAME mean and sd per layer (and, second, the same per-voxel level F), turned back into grey with generate()'s own floor + clip.
Prints q1 / q99 / zero share of Gaussian minus real in grey, skewness, excess kurtosis. Then the same after a fixed monotone map of r fitted on the other half of the windows."""
import sys, os; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, cg4; from scipy import stats
S = os.path.dirname(os.path.dirname(H))
for f in (0, 1):
    P = cg4.Pack(f'{S}/data/cgen4/pack_v1', f); out = {}
    for kind in ('blank', 'ink'):
        Q = []; i = 0; per = {}
        while len(Q) < 240 and i < 2000:
            rg = np.random.default_rng([41, i]); i += 1; d = P.pos(rg, r=8, mode='own') if kind == 'ink' else P.neg(rg, r=8)
            if d is None: continue
            _, med, iqr, F = cg4.prep(d['x'], d['M'], d['T'], d['pap']); M = d['M']; x = d['x'][:, M].astype(float); Fm = F[:, M]; u = rg.random(x.shape); r = ((x + u - med) / iqr - Fm) / cg4.RS; mu, sd = r.mean(1, keepdims=True), r.std(1, keepdims=True); z = rg.standard_normal(r.shape); back = lambda q: np.clip(np.floor((q * cg4.RS + Fm) * iqr + med), 0, 255); G = back(mu + sd * z); qs = lambda a: np.percentile(a, [1, 99, 99.9])
            G2 = back(mu + sd * np.sqrt(.96) * z); Q.append([*(qs(G) - qs(x)), (G == 0).mean() - (x == 0).mean(), stats.skew(r.ravel()), stats.kurtosis(r.ravel()), (x == 0).mean(), (x < 20).mean(), qs(x)[0], qs(G2)[0] - qs(x)[0], np.mean(stats.skew(r, axis=1))]); per.setdefault(d['win'].split('_')[1], []).append(Q[-1])
        Q = np.array(Q); n = ['q1', 'q99', 'q999', 'zero share', 'skew', 'ex.kurt', 'real zero share', 'real < 20 share', 'real q1', 'q1 at 96 % power', 'skew within layer']
        print('fold', f, kind, 'spots', len(Q), {a: round(float(b), 4) for a, b in zip(n, Q.mean(0))}, '| q1 diff and skew by scroll', {k: (len(v), round(float(np.mean([q[0] for q in v])), 2), round(float(np.mean([q[4] for q in v])), 2)) for k, v in per.items()}, flush=True)

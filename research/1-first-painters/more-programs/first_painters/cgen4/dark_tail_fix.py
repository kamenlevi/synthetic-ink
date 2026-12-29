"""Can a simple soft floor repair the dark tail without touching the ink? TRAIN windows only (pack_v1), no checkpoint. CPU.
Surrogate for a painted spot: real residual of another blank spot (same window), mixed with Gaussian noise of share a so that q1 is about 4 grey too dark, as in look 2. Map, per layer: lo = 2nd percentile of the VISIBLE papyrus;
values below lo go to lo + s (v - lo), s = min(1, mean excess below lo in visible papyrus / the same in the painted region), not below .4. Also applied to REAL untouched blank and REAL ink regions, where it should do nothing."""
import sys, os; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, cg4, check
S = os.path.dirname(os.path.dirname(H))
def soft(v, x, M, vis):
    """v (17,H,W) float grey painted inside M"""
    o = v.copy()
    for l in range(len(v)):
        a = x[l][vis].astype(np.float32) + .5; lo = np.percentile(a, 2); e = np.maximum(lo - a, 0).mean(); g = v[l][M]; eg = np.maximum(lo - g, 0).mean(); s = np.clip(e / max(eg, 1e-6), .4, 1); g = np.where(g < lo, lo + s * (g - lo), g); o[l][M] = g
    return o
if __name__ == '__main__':
    for f in (0, 1):
        P = cg4.Pack(f'{S}/data/cgen4/pack_v1', f); R = {k: [] for k in ('mixed', 'mixed + map', 'real blank + map', 'real ink + map')}; ink = []; i = 0
        while len(R['mixed']) < 160 and i < 2000:
            rg = np.random.default_rng([43, i]); i += 1; d = P.pos(rg, r=8, mode='own'); b = d and P.neg(rg, d=d); o = b and P.blank_for(d['M'], rg, 400, win=b['wi'])
            if not o: continue
            M, K = d['M'], d['K']; k, y, x0 = o; x = b['x'].astype(np.float32); _, med, iqr, F = cg4.prep(b['x'], M, b['T'], b['pap']); sl = (slice(None), slice(y, y + cg4.S), slice(x0, x0 + cg4.S)); xo = np.asarray(P.sv[k][sl]); _, m2, q2, F2 = cg4.prep(xo, M, np.zeros_like(b['T']), P.pap[k][sl[1:]]); r = ((xo + rg.random(xo.shape) - m2) / q2 - F2) / cg4.RS
            mu, sd = (g[:, M] for g in (r, r)); mu, sd = mu.mean(1)[:, None, None], sd.std(1)[:, None, None]; a = .25; mix = mu + np.sqrt(1 - a) * (r - mu) + np.sqrt(a) * sd * rg.standard_normal(r.shape)
            v = (mix * cg4.RS + F) * iqr + med; vis = ~M & b['pap']; z = np.zeros_like(x); fin = lambda q, base: np.where(M, np.clip(np.floor(q), 0, 255), base).astype(np.uint8); ms = lambda q: (lambda t: (t[0], np.array(t[1])))(check.measure(q, M, K, z)); ref = ms(b['x']); A = ms(fin(v, b['x'])); B = ms(fin(soft(v, b['x'], M, vis), b['x'])); C = ms(fin(soft(x + .5, b['x'], M, vis), b['x'])); rd = ms(d['x']); D = ms(fin(soft(d['x'] + np.float32(.5), d['x'], M, ~M & d['pap']), d['x'])); j = {s: n for n, s in enumerate(check.SC)}
            cmp = lambda p, q: [p[1][j['q1']] - q[1][j['q1']], p[1][j['zero']] - q[1][j['zero']], np.log(p[1][j['band0.5-1']] / q[1][j['band0.5-1']]), np.log(p[1][j['band2-4']] / q[1][j['band2-4']]), np.abs(p[0] - q[0]).mean()]
            R['mixed'].append(cmp(A, ref)); R['mixed + map'].append([*cmp(B, ref)[:4], cmp(B, A)[4]]); R['real blank + map'].append(cmp(C, ref)); R['real ink + map'].append(cmp(D, rd)); ink.append(D[0] - rd[0])
        for k, v in R.items(): v = np.array(v).mean(0); print('fold', f, f'{k:18s} q1 diff {v[0]:+.2f} grey | zero share {v[1]:+.4f} | band .5-1 x {np.exp(v[2]):.3f}, 2-4 x {np.exp(v[3]):.3f} | layer mean over the letter moved by {v[4]:.3f} grey', flush=True)
        print('   mean signed move of real ink per layer, largest', round(float(np.abs(np.mean(ink, 0)).max()), 3), 'grey')

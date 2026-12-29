"""r5_sharp.py power|false M DESIGN: the judge's invitation of 23:37:29. Which interval sees more, with false BETTER at or below 5 % in every case? All rules are judged on the same made-up draws; world, layout and stages as in r5_seg.py.
RULES  today = larger of place and segment error, row by row, the smaller degrees of freedom, two-sided | satt = the same errors, degrees of freedom weighed by how much each part really adds (Welch-Satterthwaite) | pool = satt, and the place and segment errors averaged over the rows before the larger is taken | ...1 = one-sided: the whole 2 % + 3 % is spent on BETTER, since only that word can promote
Cases for 'false': luck shared by a segment 0 / 10 / 20 / 50 %, reader share 0 / .5 / 1, starts as seen or loud, all rows alike or one row twice as noisy in places and starts."""
import sys, numpy as np; from scipy import stats; import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import r5_seg as B
n, hf, sg, w, G, T, DES = B.n, B.hf, B.sg, B.w, B.G, B.T, B.DES; RULES = ('today', 'satt', 'pool', 'today1', 'satt1', 'pool1')
def sim(des, m, q=0., true=.03, P=.0031, s=.0049, share=.5, sl=.35, noisy=False, W=4000, seed=0, a=(.02, .03)):
    r = np.random.default_rng([seed, m, len(des), int(q * 100), int(share * 10), int(s * 1e4), int(noisy)]); R, k, c1, c2 = DES[des]; f = np.ones(m + 1); f[-1] = 7 ** .5 if noisy else 1.; f = f[None, :, None]
    sd = np.array([P / 2 ** .5 / (2 * np.sqrt((w[hf == h] ** 2).sum())) for h in (0, 1)])[hf]; x = f * sd * ((1 - q) ** .5 * r.normal(0, 1, (W, m + 1, len(n))) + q ** .5 * r.normal(0, 1, (W, m + 1, G))[:, :, sg]); g = np.zeros(m); g[0] = true * sl; x = x[:, 1:] - x[:, :1] + g[:, None]
    hm = np.stack([2 * (x[..., hf == h] * w[hf == h]).sum(2) for h in (0, 1)], 2); res = w * (x - hm[..., hf]); e2 = lambda t, u: u / (u - 1) * (t ** 2).sum(2); ea, eb = e2(res, len(n)), e2(res @ T, G)
    b = f[..., None, None] * (r.normal(0, s * (share / 2) ** .5, (W, m + 1, R, 1))[..., None] + r.normal(0, s * ((1 - share) / 2) ** .5, (W, m + 1, R, 2, k))); d = b[:, 1:] - b[:, :1]; Q = d.mean(4)
    if des == 'three': Q1 = d[..., 0]; H1 = Q1.mean(2) + hm; v1 = Q1.mean(3).var(2, ddof=1); w1 = R - 1
    else: j = np.arange(R // 2); y = np.stack([Q[:, :, j, 0], Q[:, :, j + R // 2, 1]], 2); H1 = y.mean(3) + hm; v1 = y.var(3, ddof=1).mean(2); w1 = R - 2
    H2 = Q.mean(2) + hm; v2 = Q.mean(3).var(2, ddof=1); w2 = R - 1; o = {}
    for rule in RULES:
        base = rule.rstrip('1'); tail = 1 if rule.endswith('1') else 2; pa, pb = (ea.mean(1, keepdims=True), eb.mean(1, keepdims=True)) if base == 'pool' else (ea, eb); big = pb > pa; E = np.where(big, pb, pa); mult = m / (1 + .25 * (m - 1)) if base == 'pool' else 1.          # rows share the parent: squares correlate by .25
        def word(H, v, ww, al):
            dv = ww.sum(1)[:, None]; V = (v * ww).sum(1)[:, None] / dv / R; de = np.where(big, G - 1, len(n) - 2) * mult; df = np.where(big, np.minimum(G - 1, dv), dv) if base == 'today' else (E + V) ** 2 / (E ** 2 / de + V ** 2 / dv); A = H.mean(2); h = stats.t.ppf(1 - al / (tail * m), df) * np.sqrt(E + V); return (A > h) & (H > 0).all(2), A + h
        win1, up = word(H1, v1, np.full((W, m), w1 * 1.), a[0]); keep = up >= .03 * sl; win2, _ = word(H2, np.where(keep, v2, v1), np.where(keep, w2, w1) * 1., a[1]); win = win1 | (win2 & keep); o[rule] = (win[:, 0].mean(), win.any(1).mean(), (~keep & ~win)[:, 0].mean())
    return o
if __name__ == '__main__':
    what, m, des = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    if what == 'power':
        for nm, k in (('batches only', dict(share=0.)), ('half reader', {}), ('all reader', dict(share=1.)), ('half reader, loud', dict(s=.0096)), ('half reader, 10 % segment', dict(q=.1))): print(f'{m} rows, {des}, {nm:26s}', ' '.join(f'{u} {v[0]:.2f}' for u, v in sim(des, m, **k).items()))
    else:
        o = [((q, sh, s, z), sim(des, m, true=0., q=q, share=sh, s=s, noisy=z)) for q in (0., .1, .2, .5) for sh in (0., .5, 1.) for s in (.0049, .0096) for z in (False, True)]
        for u in RULES: c, v = max(((c, x[u][1]) for c, x in o), key=lambda t: t[1]); al = [x[u][1] for cc, x in o if not cc[3]]; print(f'{m} rows, {des}, {u:7s} worst false BETTER {v:.3f} (shared {c[0]}, reader {c[1]}, starts {c[2]}, one noisy row {c[3]}); worst with rows alike {max(al):.3f}')

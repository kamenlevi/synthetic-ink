"""r5_design3.py: the judge's question of 23:20:57. Same GPU cost, 6 runs a row at stage 1, 12 at the end, both halves; the interval is ALWAYS over the starting readers' means.
  three = readers 511-513, each on both halves at stage 1, new batches at stage 2
  four  = readers 511-514, two a half at stage 1, then the other half: 4 runs a row, then 8. four2 = the same with two batch seeds each time: 8, then 16
  six   = readers 511-516: at stage 1 each on ONE half (three a half), at stage 2 each on its OTHER half
BETTER = interval above 0 and, with 'both', both halves' gaps above 0 too. Spread at stage 2: over the rows still running ('left'), or a dropped row also counts with its stage 1 spread ('all'), which can only be too large.
share = part of the start noise that belongs to the reader; same = that luck is the same on both halves. Made-up worlds only."""
import numpy as np, sys; from scipy import stats; W = 8000
def sim(design='six', m=3, true=.03, P=.0031, s=.0049, share=.5, same=True, half=0., both=True, pool='all', sl=.35, seed=0):
    r = np.random.default_rng([seed, m, len(design) if design != 'four' else 9]); R = dict(three=3, four=4, four2=4, six=6)[design]; c1, c2 = dict(three=(6, 12), six=(6, 12), four=(4, 8), four2=(8, 16))[design]; A = (W, m + 1)
    pl = r.normal(0, P / 2 ** .5, A + (2,)); u = r.normal(0, s * (share / 2) ** .5, A + (R, 1 if same else 2)) * np.ones((1, 1, 1, 2)); k = 2 if design in ('three', 'four2') else 1; b = r.normal(0, s * ((1 - share) / 2) ** .5, A + (R, 2, k))
    g = np.zeros(m); g[0] = true * sl; tr = g[None, :, None] + half * sl * r.normal(0, 1, (W, m, 2))          # 'half': on each half the gain strays by its own draw of this spread
    x = u[..., None] + b; d = x[:, 1:] - x[:, :1]; dp = pl[:, 1:] - pl[:, :1] + tr          # d[world, row, reader, half, run]
    if design != 'three':
        q = d.mean(4); R2 = R // 2; i = np.arange(R2); h1 = np.stack([q[:, :, i, 0], q[:, :, i + R2, 1]], 2); H1 = h1.mean(3) + dp; v1 = h1.var(3, ddof=1).mean(2); w1 = 2 * (R2 - 1); n1 = R; H2 = q.mean(2) + dp; v2 = q.mean(3).var(2, ddof=1); w2 = R - 1; n2 = R
    else:
        q = d[..., 0]; H1 = q.mean(2) + dp; v1 = q.mean(3).var(2, ddof=1); w1 = 2; n1 = 3; q = d.mean(4); H2 = q.mean(2) + dp; v2 = q.mean(3).var(2, ddof=1); w2 = 2; n2 = 3
    def word(H, v, w, n, a):
        G = H.mean(2); df = w.sum(1); V = (v * w).sum(1) / np.maximum(df, 1); h = (stats.t.ppf(1 - a / (2 * m), np.maximum(df, 1)) * np.sqrt(P ** 2 / 2 + V / n))[:, None]; return (G > h) & ((H > 0).all(2) | (not both)), G + h
    win1, up = word(H1, v1, np.full((W, m), w1), n1, .02); keep = up >= .03 * sl; v = np.where(keep, v2, v1); w = np.where(keep, w2, w1 if pool == 'all' else 0); win2, _ = word(H2, v, w, n2, .03); win = win1 | (win2 & keep); runs = np.where(keep, c2, c1).sum(1) + np.where(keep.any(1), c2, c1)
    return dict(see=win[:, 0].mean(), any=win.any(1).mean(), runs=runs.mean(), first=win1[:, 0].mean(), lost=(~keep & ~win)[:, 0].mean())
if __name__ == '__main__':
    D = ('three', 'four', 'four2', 'six'); S = ((0, True), (.5, True), (1, True), (.5, False), (1, False)); nm = ['batches only', 'half reader, same luck on both halves', 'all reader, same luck', 'half reader, own luck a half', 'all reader, own luck a half']
    for m in map(int, sys.argv[1:] or (3, 4, 6)):
        print(f'== {m} rows. A true +.030 is seen (all with both halves above 0) | left only | without the both-halves rule | seen at stage 1 | runs with parent | true one dropped')
        for (sh, sa), n in zip(S, nm):
            for z in D: k = dict(design=z, m=m, share=sh, same=sa); a = sim(**k); print(f"{n:38s} {z:5s} {a['see']:.2f} | {sim(**k, pool='left')['see']:.2f} | {sim(**k, both=False)['see']:.2f} | {a['first']:.2f} | {a['runs']:.0f} | {a['lost']:.4f}")
        print('   half reader, same luck, other noise: places .0025 / .0036 | starts .0035 / .0096 | scale .20:', {z: [round(float(sim(design=z, m=m, **x)['see']), 2) for x in (dict(P=.0025), dict(P=.0036), dict(s=.0035), dict(s=.0096), dict(sl=.2))] for z in D})
        print('   ANY FALSE BETTER, all rows equal, worst over the five kinds of luck: as seen / loud .0096:', {z: [round(float(max(sim(design=z, m=m, true=0., s=s, share=a, same=b)['any'] for a, b in S)), 4) for s in (.0049, .0096)] for z in D}, '| pooled over rows left:', {z: [round(float(max(sim(design=z, m=m, true=0., s=s, share=a, same=b, pool='left')['any'] for a, b in S)), 4) for s in (.0049, .0096)] for z in D})
        print('   a gain that strays on each half by a spread of .010 / .020 / .040: any false BETTER with the both-halves rule', {z: [round(float(sim(design=z, m=m, true=0., half=x)['any']), 3) for x in (.01, .02, .04)] for z in D}, 'without', {z: [round(float(sim(design=z, m=m, true=0., half=x, both=False)['any']), 3) for x in (.01, .02, .04)] for z in D})

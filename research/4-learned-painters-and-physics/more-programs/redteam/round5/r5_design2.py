"""r5_design2.py: round 5's designs again, with the skeptic's points (SKEPTIC_ROUND5.md 036be1dd). Made-up worlds only. Raw = scale x full.
Changes against r5_design.py 532a3c0d: stage 2 pools the spread over every row, a dropped row with its stage 1 runs only (pooling over the rows left would cost about 5 points of power); equal worlds have NO better row and every row is counted; part of the spread may belong to the three starting readers ('reader share'); a painter's gain may differ between the halves; the drop line may use another scale than the true one; two ways to form the start error: over runs, or over the three readers' means."""
import numpy as np, sys; from scipy import stats; W = 4000
def sim(P=.0031, s=.0049, m=3, H=2, n1=6, n2=12, a1=.02, a2=.03, true=.03, sl=.35, share=0., half=0., drop_sl=None, by='runs', same=False, seed=0):
    r = np.random.default_rng([seed, m, H, n1, n2 or 0]); n = n2 or n1; R3 = 3; per = n // H          # runs of one half: reader 0, 1, 2, 0, 1, 2, ...
    pl = r.normal(0, P / 2 ** .5, (W, m + 1, H)); rd = r.normal(0, s * (share / 2) ** .5, (W, m + 1, 1 if same else H, R3)) * np.ones((1, 1, H, 1)); e = r.normal(0, s * ((1 - share) / 2) ** .5, (W, m + 1, H, per)) + rd[..., np.arange(per) % R3]; g = np.zeros(m); g[0] = true * sl; tr = (g + 0.)[None, :, None] + r.normal(0, half * sl, (W, m, H)) * (half > 0); d = e[:, 1:] - e[:, :1]; dp = pl[:, 1:] - pl[:, :1] + tr
    def cut(k, rm=False): q = d[..., :k // H]; return np.stack([q[..., i::R3].mean(-1) for i in range(R3)], -1) if by == 'readers' or rm else q
    def look(k, a, on):
        if by == 'trio':          # three reader means over both halves: the safe way if a reader's luck is the same on both
            q = cut(k, True).mean(2); G = (cut(k, True) + dp[..., None]).mean((2, 3)); v = q.var(-1, ddof=1); n_ = np.maximum(on.sum(1), 1); v = (v * on).sum(1) / n_; return G, (stats.t.ppf(1 - a / (2 * m), n_ * 2) * np.sqrt(P ** 2 / H + v / 3))[:, None]
        q = cut(k); c = q.shape[-1]; v = q.var(-1, ddof=1).mean(-1); w = on * (c - 1.); q1 = cut(n1); c1 = q1.shape[-1]
        if by == 'runs': v = np.where(on > 0, v, q1.var(-1, ddof=1).mean(-1)); w = np.where(on > 0, c - 1., c1 - 1.)          # by readers: a dropped row's means rest on fewer runs, so only the rows left count
        df = np.maximum(w.sum(1), c - 1.) * H; v = (v * w).sum(1) / np.maximum(w.sum(1), 1); G = (q.mean(-1) + dp).mean(-1); return G, (stats.t.ppf(1 - a / (2 * m), df) * np.sqrt(P ** 2 / H + v / (c * H)))[:, None]
    G, h = look(n1, a1, np.ones((W, m))); win = G > h; keep = G + h >= .03 * (drop_sl or sl)
    if n2: G2, h2 = look(n2, a2, keep); win = win | (keep & (G2 > h2)); runs = np.where(keep, n2, n1).sum(1) + np.where(keep.any(1), n2, n1)
    else: runs = np.full(W, (m + 1) * n1)
    return dict(see=win[:, 0].mean(), any=win.any(1).mean(), runs=runs.mean(), lost=(~keep & ~win)[:, 0].mean())
if __name__ == '__main__':
    B = {'today: six rows, 3 runs, one half': dict(m=6, H=1, n1=3, n2=None, a1=.05), 'six rows, two stages, both halves': dict(m=6), 'three rows, two stages, both halves': dict(m=3)}
    print('A. true +.030 seen: noise as seen | places .0025 | places .0036 | starts .0035 | starts .0096 | places .0045 | scale .20')
    for b, k in B.items(): print(f'{b:36s}', ' | '.join(f'{sim(**{**k, **x})["see"]:.2f}' for x in ({}, dict(P=.0025), dict(P=.0036), dict(s=.0035), dict(s=.0096), dict(P=.0045), dict(sl=.20))), '| runs, parent included', round(sim(**k)['runs']))
    print('B. any false BETTER, all rows equal: reader share 0 | half | all, error over runs || the same, error over reader means || loud .0096, all, runs || seen with error over reader means, share 0 | half | all')
    for b, k in list(B.items())[1:]: print(f'{b:36s}', ' | '.join(f'{sim(**k, true=0., share=x)["any"]:.3f}' for x in (0, .5, 1)), '||', ' | '.join(f'{sim(**k, true=0., share=x, by="readers")["any"]:.3f}' for x in (0, .5, 1)), '||', f'{sim(**k, true=0., share=1, s=.0096)["any"]:.3f}', '||', ' | '.join(f'{sim(**k, share=x, by="readers")["see"]:.2f}' for x in (0, .5, 1)))
    print('C. a gain that strays between the halves by .010 / .020 (full units), no true mean gain, any false BETTER:', {b: [round(float(sim(**k, true=0., half=x)['any']), 3) for x in (.01, .02)] for b, k in list(B.items())[1:]})
    print('D. a true +.030 dropped: right scale / true scale .20 but line at .35 / true .35, line at .25:', {b: [round(float(sim(**k)['lost']), 4), round(float(sim(**k, sl=.2, drop_sl=.35)['lost']), 3), round(float(sim(**k, drop_sl=.25)['lost']), 4)] for b, k in list(B.items())[1:]})
    print('E. a reader\'s luck is the SAME on both halves. any false BETTER, all rows equal, error over runs, share .5 | 1 | 1 and loud || error over three reader means, share .5 | 1 | 1 and loud || seen then, share 0 | .5 | 1')
    for b, k in list(B.items())[1:]: print(f'{b:36s}', ' | '.join(f'{sim(**k, true=0., same=True, share=x, s=s)["any"]:.3f}' for x, s in ((.5, .0049), (1, .0049), (1, .0096))), '||', ' | '.join(f'{sim(**k, true=0., same=True, share=x, s=s, by="trio")["any"]:.3f}' for x, s in ((.5, .0049), (1, .0049), (1, .0096))), '||', ' | '.join(f'{sim(**k, same=True, share=x, by="trio")["see"]:.2f}' for x in (0, .5, 1)))

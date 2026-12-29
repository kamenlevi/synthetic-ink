"""r5_design.py: designs for round 5, made-up worlds with the first look's noise. Raw units = .35 x full. A row's true gain +.030 full unless said.
Noise of one gap: places error P per half (B half assumed like A), spread s from run to run. Runs are split over the halves used. Filed interval: t shared over m rows (Bonferroni), run spread pooled over rows and halves, as rank_ft.py does for one half.
Two stages: look 1 after n1 runs a row at a1, drop rows whose upper end lies below +.030; look 2 on the rows left with n2 runs in all, at a2 (a1 + a2 = .05). A row is BETTER if either look shows it."""
import numpy as np; from scipy import stats; W = 6000; SL = .35; LOSS = .03 * SL
def sim(P, s, m, H, n1, n2=None, a1=.05, a2=0., true=.03, sl=SL, seed=0):
    r = np.random.default_rng([seed, m, H, n1, n2 or 0]); n = n2 or n1; pl = r.normal(0, P / 2 ** .5, (W, m + 1, H)).mean(2); e = r.normal(0, s / 2 ** .5, (W, m + 1, n, 1))[..., 0]; g = np.zeros(m); g[0] = true * sl
    def look(k, a):          # runs 0..k-1, k/H in each half; spread inside a half
        d = e[:, 1:, :k] - e[:, :1, :k]; q = d.reshape(W, m, k // H, H); v = q.var(2, ddof=1).mean((1, 2)); G = d.mean(2) + pl[:, 1:] - pl[:, :1] + g; h = stats.t.ppf(1 - a / (2 * m), m * H * (k // H - 1)) * np.sqrt(P ** 2 / H + v / k); return G, h[:, None]
    G, h = look(n1, a1); win = G > h; keep = (G + h >= .03 * sl) & ~win; runs = np.full((W, m), n1)
    if n2: G2, h2 = look(n2, a2); win = win | (keep & (G2 > h2)); runs = np.where(keep, n2, n1)
    fw = win[:, 1:].any(1).mean() if m > 1 else 0; return win[:, 0].mean(), fw, runs.sum(1).mean() + (np.where(keep.any(1), n2, n1).mean() if n2 else n1), 1 - (keep | win)[:, 0].mean()
if __name__ == '__main__':
    N = (('as seen', .0031, .0049), ('starts quiet', .0031, .0035), ('starts loud', .0031, .0096), ('places loud', .0045, .0049)); print('share of worlds where a true +.030 is seen | at .20 instead of .35 | false BETTER among equal rows | runs a round, parent included')
    for nm, m, H, n1, n2, a1, a2 in (('today: 3 runs, A half', 6, 1, 3, None, .05, 0), ('6 runs, A half', 6, 1, 6, None, .05, 0), ('12 runs, A half', 6, 1, 12, None, .05, 0), ('6 runs, both halves', 6, 2, 6, None, .05, 0), ('8 runs, both halves', 6, 2, 8, None, .05, 0), ('10 runs, both halves', 6, 2, 10, None, .05, 0), ('3 rows, 6 runs, both', 3, 2, 6, None, .05, 0), ('3 rows, 8 runs, both', 3, 2, 8, None, .05, 0), ('two stages 6 then 12, both', 6, 2, 6, 12, .02, .03), ('3 rows, two stages 6 / 12', 3, 2, 6, 12, .02, .03)):
        print(f'{nm:28s}', ' | '.join(f"{q}: {p[0]:.2f} / {sim(P, s, m, H, n1, n2, a1, a2, sl=.2)[0]:.2f}, false {p[1]:.3f}, {p[2]:.0f} runs, true one dropped {p[3]:.3f}" if n2 else f"{q}: {p[0]:.2f} / {sim(P, s, m, H, n1, n2, a1, a2, sl=.2)[0]:.2f}, false {p[1]:.3f}, {p[2]:.0f} runs" for q, P, s in N for p in [sim(P, s, m, H, n1, n2, a1, a2)]))
    print('drop rule after 6 runs, both halves, as seen, m = 6: share dropped for a true gain of', {t: round(1 - float(np.mean([(1 - sim(.0031, .0049, 6, 2, 6, 12, .02, .03, true=t, seed=i)[3]) for i in range(3)])), 3) for t in (.03, .015, 0., -.015, -.03)})

"""The bounds of the judge (59): ADD and ADDC, exactly as tested by coverage2.py ce5a63a0, for runs where every cell scores the same letters. Scores as in analyze.py: per class a mean over places with weight sqrt(letters), classes .45 / .35 / .20.
X[arm] = array (cells, seeds, places, 3): mean gain of a place's letters of a class; N = letters (places, 3). Arms of one cell and seed are paired. ADDC may decide only if no seed number is used in two cells."""
import numpy as np; from scipy import stats; MIX = np.array([.45, .35, .20]); NB = 2000
class Rule:
    def __init__(s, X, N, nb=NB, seed=59):
        s.X, s.W, m = X, np.sqrt(N), len(N); s.C, s.k = next(iter(X.values())).shape[:2]; r = s.r = np.random.default_rng(seed); s.B = np.concatenate([np.ones((1, m)), np.stack([np.bincount(r.integers(0, m, m), minlength=m) for _ in range(nb)])]); s.m = m
    def mix(s, bins): q = np.where(np.isin(np.arange(3), bins), MIX, 0); return q / q.sum()
    def level(s, M, bins=(0, 1, 2)):
        """M (places, 3) -> score: all places, then every bootstrap of places"""
        d = s.B @ s.W; l = (s.B @ (s.W * M)) / np.maximum(d, 1e-9); q = s.mix(bins)[None] * (d > 0); return (l * q).sum(1) / np.maximum(q.sum(1), 1e-9)
    def cells(s, D, bins): w = s.W / np.maximum(s.W.sum(0), 1e-9) * s.mix(bins); return (D * w).sum((2, 3))                             # (cells, seeds): score of every run
    def parts(s, D, bins):
        y = s.cells(D, bins); z = s.level(D.mean((0, 1)), bins); p = (s.W / np.maximum(s.W.sum(0), 1e-9) * s.mix(bins)).sum(1); me = 1 / (p ** 2).sum(); x = y.var(1, ddof=1) / s.k / s.C ** 2; return y, z, me, z[1:].var() * me / (me - 1), y.mean(0).var(ddof=1) / s.k, x.sum(), x.sum() ** 2 / max((x ** 2 / (s.k - 1)).sum(), 1e-30)
    def bound(s, a, b=None, bins=(0, 1, 2), lv=.975):
        """score of a, or of a - b -> value, half-widths of ADD and ADDC at one-sided lv, and the seeds' correlation between cells is left to corr()"""
        D = s.X[a] - (s.X[b] if b else 0); y, z, me, vp, s1, s2, dc = s.parts(D, bins); tp = stats.t.ppf(lv, me - 1) ** 2 * vp; return dict(v=float(y.mean()), add=float(np.sqrt(tp + stats.t.ppf(lv, s.k - 1) ** 2 * s1)), addc=float(np.sqrt(tp + stats.t.ppf(lv, dc) ** 2 * s2)), runs=y.round(4).tolist(), places=float(me), seed_df=float(dc))
    def draws(s, arms, bins=(0, 1, 2)):
        """joint made-up repeats of several arms' scores (for ratios): places redrawn, seed noise from each cell's own spread with a t-like tail -> (arms, 1 + NB); first column = the data"""
        Z = np.stack([s.level(s.X[a].mean((0, 1)), bins) for a in arms]); Y = np.stack([s.cells(s.X[a], bins) for a in arms]); n = Z.shape[1] - 1; r = np.random.default_rng(5900); d = Y - Y.mean(2, keepdims=True); e = sum(d[:, c] @ r.standard_normal((s.k, n)) for c in range(s.C)) / np.sqrt((s.k - 1) * s.k) / s.C; df = s.C * (s.k - 1); Z[:, 1:] += e / np.sqrt(r.chisquare(df, n) / df); return Z
    def corr(s, a, b):
        """report-only: correlation of the paired seed effects between the first two cells (the checker, 14:22); with 3 seeds a very weak check"""
        y = s.cells(s.X[a] - s.X[b], (0, 1, 2)); return float(np.corrcoef(y[0], y[1])[0, 1]) if s.C > 1 and s.k > 2 else float('nan')
def table(val, g, b, m): N = np.zeros((m, 3)); M = np.zeros((m, 3)); np.add.at(N, (g, b), 1); np.add.at(M, (g, b), val); return M / np.maximum(N, 1), N

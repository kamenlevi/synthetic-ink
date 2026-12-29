"""seg_ftr.py: the test page, a print beside the loss test's one reading, no word: is the places error too small because places of one segment share their luck?
For each gap (mean over the three starts), the same places formula twice: once with every place on its own, once with whole segments (8 by name) as the unit. ratio = segments / places; about 1 when places are independent. With 8 segments the ratio itself is rough: its range for independent places comes from 2,000 made-up draws on the same places.
  read GO READ_FTR.json OUT S511 S512 S513 | selftest"""
import sys, os, json; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import beside_ftr as B, numpy as np; from scipy import stats
R, F, Q = B.R, B.F, B.Q; ME = os.path.abspath(__file__); Q.md5f(B.__file__) == '9d14227e0030249adbbba38b4263db01' or Q.stop('beside_ftr.py')
def units(pl): Z = Q.Places(pl); s = np.unique([x.split('_')[1] for x in Z.u], return_inverse=True)[1]; return Z, s
def err(Z, s, v):
    """(estimate, error over places, error over segments): weights sqrt(letters a place), as Places.f; sum of squared unit totals of the residuals, x G / (G - 1)"""
    w = np.sqrt(Z.n); m = Z.pm(v) / w; f = float((w * m).sum() / w.sum()); r = w * (m - f); k = lambda t: float(np.sqrt(len(t) / (len(t) - 1) * (t ** 2).sum()) / w.sum()); return f, k(r), k(np.bincount(s, r))
def null(Z, s, n=2000):
    g = np.random.default_rng(8); w = np.sqrt(Z.n); o = []
    for _ in range(n): m = g.normal(0, 1, len(w)) ; f = (w * m).sum() / w.sum(); r = w * (m - f); k = lambda t: np.sqrt(len(t) / (len(t) - 1) * (t ** 2).sum()); o.append(k(np.bincount(s, r)) / k(r))
    return np.percentile(o, [2.5, 50, 97.5])
def table(S, pl):
    Z, s = units(pl); lo, md, hi = null(Z, s); J = {}
    for a, b, _ in R.GAPS: d = S[a] - S[b]; f, p, q = err(Z, s, d.mean(0)); vb = float(np.var([Z.f(x) for x in d], ddof=1)) / 3; h = float(stats.t.ppf(.975, s.max())) * (q * q + vb) ** .5; J[f'{a} - {b}'] = dict(gap=f, places=p, segments=q, ratio=q / p, lo=f - h, hi=f + h)
    return J, (float(lo), float(md), float(hi)), int(s.max() + 1)
def show(J, n, G): return [f"BESIDE, no word: {k}: error over places {v['places']:.4f}, over the {G} segments {v['segments']:.4f}, ratio {v['ratio']:.2f}; interval with the segment error (t with {G - 1} df, not shared) [{v['lo']:+.4f}, {v['hi']:+.4f}]" for k, v in J.items()] + [f'For independent places the ratio lies in {n[0]:.2f} to {n[2]:.2f} (95 % of made-up draws, middle {n[1]:.2f}).']
def read(go, filed, out, *fs): B.ME = ME; B.lock(go, filed, out, 'LOSS TEST SEGMENTS MAY BE READ'); S, pl = B.arms(fs); J, n, G = table(S, pl); G == 8 or Q.stop('segments'); B.put(out, show(J, n, G), dict(gaps=J, null=n))
def selftest():
    pl = np.load(B.LST, allow_pickle=False)['place']; Z, s = units(pl); g = np.unique(pl, return_inverse=True)[1]; r = np.random.default_rng(1); ok = [s.max() + 1 == 8]; o = {0.: [], .5: []}
    for q in o:
        for _ in range(300): x = (1 - q) ** .5 * r.normal(0, 1, len(Z.n)) + q ** .5 * r.normal(0, 1, 8)[s]; f, a, b = err(Z, s, .03 * x[g] + r.normal(0, .02, len(pl))); o[q].append((f, a, b))
    A, C = np.array(o[0.]), np.array(o[.5]); lo, md, hi = null(Z, s, 500); ok += [abs(A[:, 1].mean() / A[:, 0].std() - 1) < .15, .8 < np.median(A[:, 2] / A[:, 1]) < 1.2, np.median(C[:, 2] / C[:, 1]) > hi, (C[:, 2] ** 2).mean() ** .5 / C[:, 0].std() > .6]
    print('independent places: true spread %.4f, places error %.4f, segment error %.4f | half the luck shared: %.4f, %.4f, %.4f' % (A[:, 0].std(), A[:, 1].mean(), A[:, 2].mean(), C[:, 0].std(), C[:, 1].mean(), C[:, 2].mean())); S = {a: .02 * r.normal(0, 1, (3, len(pl))) for a in B.ARMS}; print('\n'.join(show(*table(S, pl)))); p = os.fork()
    if p == 0: sys.stdout = open(os.devnull, 'w'); read('/none', '/none', '/none', '/none'); os._exit(0)
    ok.append(os.waitstatus_to_exitcode(os.waitpid(p, 0)[1]) != 0); print('SEG SELFTEST', 'PASS' if all(ok) else 'FAIL', [bool(x) for x in ok]); return all(ok)
if __name__ == '__main__': sys.exit(0 if selftest() else 1) if sys.argv[1] == 'selftest' else read(*sys.argv[2:])

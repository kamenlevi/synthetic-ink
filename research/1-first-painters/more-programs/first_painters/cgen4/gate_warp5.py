"""Gate for cgen v5-warp (DESIGN_V5.md 'Planting bank'; the judge the test rulesd): can a classifier tell warped letter masks from real ones? Runs ONCE, after filing. Masks only, no CT, no ink reader.
Letters: every source letter of warp5.letters (training windows of both v5 folds), one warp each, against the same letters unwarped. Only letters that have a valid warp at k = 1 AND at k = 3 are used, in both comparisons.
Classifier: the mean of three members, each trained from scratch, cross-fitted.
  TUNERS: the 22 + 3 shape numbers of TUNERS's warp_check.py (81f05d5e's rule: values and squares, logistic, penalty .1), taken from the whole letter instead of its middle 128 px.
  SHAPE: 60 more numbers on top of them (stroke width along the centre line and how it changes, ends, crossings, edge directions in 12 bins, hull, edge roughness at six scales, size) -> five small neural nets (48 hidden units).
  PIXELS: a small convolutional net that sees the mask at full resolution (128-px crops around edge points) and the whole letter at 1/4 resolution.
Folds: surface components (>= 1 %, chained) stay whole; 5 folds; three partitions (seeds 0, 1, 2), scores averaged. A warped letter is always in the fold of its original; a joined end comes from the same component. CI: 1,000 draws of components, seed 0, 2.5-97.5 %.
Reading, fixed before the run (k = 1 is the gate, k = 3 the positive control with the same classifier, folds and seeds):
  UNINFORMATIVE if the control's AUC has CI low <= .70, or if more than 20 % of the letters of a bin have no valid warp (v5-warp is then not used).
  PASS if the AUC is <= .60, for the mean score and for each member alone (stricter than the filed text, which asks for one classifier). FAIL otherwise. Per bin: report-only.

       gate_warp5.py shapes OUT_DIR       made-up shapes only (shapes5.py)
       gate_warp5.py realreal OUT_DIR     real letters split at random into two groups: must give about .5"""
import os; NT = 4; os.environ.setdefault('OMP_NUM_THREADS', str(NT)); os.environ.setdefault('VECLIB_MAXIMUM_THREADS', str(NT))
import json, sys, time; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import numpy as np, cv2; from scipy import ndimage as ndi; from multiprocessing import get_context; import cg5, warp5 as W
BINS = cg5.BINS; BAR, POWER, LOST = .60, .70, .20; PARTS, NF = (0, 1, 2), 5; C = 128
# ---------------------------------------------------------------- numbers of one mask
def forge(m):
    """warp_check.py's F, line for line, on the whole mask"""
    d = ndi.distance_transform_edt(m); a = m.sum(); b = m & ~ndi.binary_erosion(m); p = max(b.sum(), 1); rg = d[(d == ndi.maximum_filter(d, 5)) & m]; yy, xx = np.nonzero(m); c = np.cov(np.c_[yy, xx].T); w = np.linalg.eigvalsh(c); hull = (yy.max() - yy.min() + 1) * (xx.max() - xx.min() + 1); out = [np.log(a), np.log(p), np.log(p * p / a), np.log(rg.mean()), rg.std() / rg.mean(), np.log(d.max()), np.log(w[1] / w[0]), np.log(w.sum()), a / hull, ndi.label(m)[1], ndi.label(~m)[1]]
    for q in (1., 2., 4., 8.): g = ndi.gaussian_filter(m.astype('f4'), q); out += [np.abs(g - m).sum() / p, ((g > .5) ^ m).sum() / p]
    gy, gx = np.gradient(ndi.gaussian_filter(m.astype('f4'), 1.5)); t = np.arctan2(gy, gx)[b]; h = np.hypot(gy, gx)[b]; return out + [(h * np.cos(2 * t)).sum() / h.sum(), (h * np.sin(2 * t)).sum() / h.sum(), (h * np.cos(4 * t)).sum() / h.sum()]
def more(m):
    sk = W.thin(m); D = ndi.distance_transform_edt(m); w = 2 * D[sk]; nb = ndi.convolve(sk.astype(int), np.ones((3, 3), int), mode='constant')[sk] - 1; q = np.percentile(w, [5, 25, 50, 75, 95]); ys, xs = np.nonzero(m); h, l = np.ptp(ys) + 1, np.ptp(xs) + 1; a = m.sum(); ct = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]; ct = max(ct, key=len); hu = cv2.convexHull(ct); P = cv2.arcLength(ct, True); o = [*np.log(q), w.std() / w.mean(), np.log(sk.sum()), (nb == 1).sum(), (nb >= 3).sum(), np.log(h), np.log(l), np.log(h / l), np.log(max(h, l)), a / max(cv2.contourArea(hu), 1), P / max(cv2.arcLength(hu, True), 1), W.holes(m)]
    W2 = np.where(sk, 2 * D, 0.); s0 = sk.astype(float); lw = W2[sk]
    for s in (2, 5, 10, 20): z = ndi.gaussian_filter(W2, s)[sk] / np.maximum(ndi.gaussian_filter(s0, s)[sk], 1e-6); o += [np.abs(lw - z).mean() / lw.mean(), z.std() / lw.mean()]           # how fast the width changes along the stroke
    c = ct[:, 0].astype(float); n = len(c)
    for s in (1, 2, 3, 5, 8, 13):                                                             # edge roughness and bending, scale by scale
        g = ndi.gaussian_filter1d(c, s, axis=0, mode='wrap'); d1 = np.gradient(g, axis=0); d2 = np.gradient(d1, axis=0); kp = (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / np.maximum((d1 ** 2).sum(1), 1e-3) ** 1.5; o += [np.hypot(*(c - g).T).mean(), np.log(np.abs(kp).mean() + 1e-4), np.log(kp.std() + 1e-4)]
    gy, gx = np.gradient(ndi.gaussian_filter(m.astype('f4'), 1.5)); t = np.arctan2(gy, gx) % np.pi; hs = np.histogram(t, 12, (0, np.pi), weights=np.hypot(gy, gx))[0]; o += list(np.sqrt(hs / hs.sum())); e = np.linalg.eigh(np.cov(np.c_[ys, xs].T))[1][:, 1]; o += [2 * e[0] * e[1], e[0] ** 2 - e[1] ** 2]
    qx = np.abs(np.diff(m.astype(int), axis=1)).sum() / P; qy = np.abs(np.diff(m.astype(int), axis=0)).sum() / P; return o + [qx, qy, np.log(a) - 2 * np.log(q[2]), np.log(sk.sum() / q[2])]
def crops(m, rng, n): b = np.argwhere(m & ~ndi.binary_erosion(m)); z = np.pad(m, C // 2); return np.stack([z[y:y + C, x:x + C] for y, x in b[rng.integers(len(b), size=n)]])
def whole(m):
    o = np.zeros((384, 384), np.float32); h, w = (min(384, v) for v in m.shape); a, b = (m.shape[0] - h) // 2, (m.shape[1] - w) // 2; c, d = (384 - h) // 2, (384 - w) // 2; o[c:c + h, d:d + w] = m[a:a + h, b:b + w]; return (cv2.resize(o, (96, 96), interpolation=cv2.INTER_AREA) * 255).astype(np.uint8)
def tight(m): y, x = np.nonzero(m); return np.pad(m[y.min():y.max() + 1, x.min():x.max() + 1], 12)
def describe(a):
    m, seed = a; cv2.setNumThreads(1); m = tight(m); r = np.random.default_rng([91, seed]); f = forge(m); return f, f + more(m), np.packbits(crops(m, r, 24), axis=-1), whole(m)
# ---------------------------------------------------------------- members: fit(train) -> scores of the test letters
def fit_lr(X, y, lam=.1, it=50):
    """TUNERS's judge.fit_lr"""
    mu, sd = X.mean(0), X.std(0) + 1e-9; Z = np.c_[(X - mu) / sd, np.ones(len(X))]; b = np.zeros(Z.shape[1]); R = np.r_[np.full(X.shape[1], lam), 0]; w = np.full(len(X), 1 / len(X))
    for _ in range(it):
        p = 1 / (1 + np.exp(-np.clip(Z @ b, -30, 30))); s = np.linalg.solve((Z * (w * p * (1 - p))[:, None]).T @ Z + np.diag(R + 1e-9), Z.T @ (w * (p - y)) + R * b); b -= s
        if np.abs(s).max() < 1e-8: break
    return lambda Q: np.c_[(Q - mu) / sd, np.ones(len(Q))] @ b
def m_forge(D, y, tr, te, seed): X = D['F']; mu, sg = X[tr & (y == 0)].mean(0), X[tr & (y == 0)].std(0) + 1e-6; z = (X - mu) / sg; z = np.c_[z, z ** 2].clip(-9, 9); return fit_lr(z[tr], y[tr])(z[te])
def m_shape(D, y, tr, te, seed):
    import torch, torch.nn as nn
    X = D['X']; mu, sg = X[tr].mean(0), X[tr].std(0) + 1e-6; z = torch.from_numpy(((X - mu) / sg).clip(-6, 6).astype(np.float32)); t = torch.from_numpy(y.astype(np.float32)); I = np.flatnonzero(tr); o = 0
    for s in range(5):
        torch.manual_seed(1000 * seed + s); r = np.random.default_rng([seed, s]); n = nn.Sequential(nn.Linear(z.shape[1], 48), nn.SiLU(), nn.Dropout(.2), nn.Linear(48, 48), nn.SiLU(), nn.Linear(48, 1)); op = torch.optim.AdamW(n.parameters(), 3e-3, weight_decay=.05); E = 30; sc = torch.optim.lr_scheduler.CosineAnnealingLR(op, E); L = nn.BCEWithLogitsLoss()
        for e in range(E):
            n.train()
            for b in np.array_split(r.permutation(I), max(1, len(I) // 128)): op.zero_grad(); L(n(z[b])[:, 0], t[b]).backward(); op.step()
            sc.step()
        n.eval()
        with torch.no_grad(): o = o + n(z[te])[:, 0].numpy()
    return o / 5
def m_pixels(D, y, tr, te, seed, E=10):
    import torch, torch.nn as nn
    torch.manual_seed(7000 + seed); r = np.random.default_rng([8, seed]); cb = lambda i, o, k, s: nn.Sequential(nn.Conv2d(i, o, k, s, k // 2, bias=False), nn.BatchNorm2d(o), nn.SiLU())
    class N(nn.Module):
        def __init__(s): super().__init__(); s.a = nn.Sequential(cb(1, 8, 5, 2), cb(8, 24, 3, 1), cb(24, 32, 3, 2), cb(32, 48, 3, 2), cb(48, 64, 3, 2)); s.b = nn.Sequential(cb(1, 16, 5, 2), cb(16, 32, 3, 2), cb(32, 48, 3, 2), cb(48, 64, 3, 2)); s.f = nn.Sequential(nn.Dropout(.2), nn.Linear(256, 64), nn.SiLU(), nn.Linear(64, 1))
        def forward(s, c, w): p = lambda q: torch.cat([q.mean((2, 3)), q.amax((2, 3))], 1); return s.f(torch.cat([p(s.a(c)), p(s.b(w))], 1))[:, 0]
    net = N(); I = np.flatnonzero(tr); B = 64; st = E * (len(I) // B); op = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=.02); sc = torch.optim.lr_scheduler.OneCycleLR(op, 3e-3, st + 1); L = nn.BCEWithLogitsLoss(); t = torch.from_numpy(y.astype(np.float32))
    cr = lambda i, j: torch.from_numpy(np.unpackbits(D['C'][i, j], axis=-1)[:, None].astype(np.float32)); wh = lambda i: torch.from_numpy(D['W'][i][:, None].astype(np.float32) / 255)
    for e in range(E):
        net.train(); pm = r.permutation(I)
        for q in range(len(I) // B): b = pm[q * B:(q + 1) * B]; op.zero_grad(); L(net(cr(b, r.integers(24, size=B)), wh(b)), t[b]).backward(); op.step(); sc.step()
    net.eval(); T = np.flatnonzero(te); o = np.zeros(len(T))
    with torch.no_grad():
        for q in range(0, len(T), 128): b = T[q:q + 128]; o[q:q + 128] = sum(net(cr(b, np.full(len(b), j)), wh(b)).numpy() for j in range(0, 24, 4)) / 6
    return o
MEMBERS = dict(TUNERS=m_forge, SHAPE=m_shape, PIXELS=m_pixels)
def folds(g, seed):
    """whole components, largest first within a seeded order, each to the fold with the fewest letters"""
    u, n = np.unique(g, return_counts=True); p = np.random.default_rng(seed).permutation(len(u)); p = p[np.argsort(-np.round(np.log2(n[p])), kind='stable')]; load = np.zeros(NF); f = {}
    for i in p: k = int(load.argmin()); f[u[i]] = k; load[k] += n[i]
    return np.array([f[q] for q in g])
def auc(a, b):
    from scipy.stats import rankdata
    r = rankdata(np.r_[a, b]); return float((r[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / len(a) / len(b))
def ci(s, y, g, nb=1000):
    u = np.unique(g); by = [np.flatnonzero(g == q) for q in u]; r = np.random.default_rng(0); v = []
    for _ in range(nb):
        k = np.concatenate([by[i] for i in r.integers(len(u), size=len(u))]); a, b = s[k][y[k] == 1], s[k][y[k] == 0]
        if len(a) and len(b): v.append(auc(a, b))
    return [round(x, 4) for x in (auc(s[y == 1], s[y == 0]), *map(float, np.percentile(v, [2.5, 97.5])))]
def compare(pos, neg, gp, gn, sp, sn, log=print):
    """pos, neg = lists of descriptions; g = component, s = bin per letter -> {score: {bin or 'all': [AUC, lo, hi]}}"""
    z = pos + neg; D = dict(F=np.array([q[0] for q in z], float), X=np.array([q[1] for q in z], float), C=np.stack([q[2] for q in z]), W=np.stack([q[3] for q in z])); y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]; g, s = np.r_[gp, gn], np.r_[sp, sn]; O = {m: np.zeros(len(y)) for m in MEMBERS}; t0 = time.time()
    for p in PARTS:
        f = folds(g, p)
        for k in range(NF):
            te = f == k
            for m, fn in MEMBERS.items(): q = fn(D, y, ~te, te, 10 * p + k); O[m][te] += (q - q.mean()) / (q.std() + 1e-9) / len(PARTS)          # centred per fold without using the labels
        log(f'  partition {p} done {time.time() - t0:.0f}s')
    O = dict(mean=sum(O.values()) / 3, **O); return {m: {b: ci(*(a[k] for a in (v, y, g))) for b in ('all', *BINS) for k in [np.ones(len(y), bool) if b == 'all' else s == b] if min((y[k] == 1).sum(), (y[k] == 0).sum()) >= 10} for m, v in O.items()}
# ---------------------------------------------------------------- runs
_P = None
def _init(P): global _P; _P = P; cv2.setNumThreads(1)
def _warp(i): L = _P[i]; w1, w3 = {}, {}; a, b = W.warp(L, _P, 1, why=w1), W.warp(L, _P, 3, why=w3); r = lambda q: None if q is None else dict(K=np.packbits(q['K'], axis=-1), shape=q['K'].shape, rec=q['rec']); return r(a), r(b), w1, w3
def _cut(L): return W.cuts(L)
def pmap(fn, a, P=None):
    e = {k: os.environ[k] for k in ('OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS')}; os.environ.update({k: '1' for k in e})              # NT workers with one thread each
    try:
        with get_context('spawn').Pool(NT, _init, (P,)) as p: return p.map(fn, a, 8)
    finally: os.environ.update(e)
un = lambda q: np.unpackbits(q['K'], axis=-1)[:, :q['shape'][1]].astype(bool)
def gate(L, out, title):
    t0 = time.time(); say = lambda *a: (print(*a, flush=True), open(f'{out}/LOG.txt', 'a').write(' '.join(map(str, a)) + '\n')); n = lambda I: {b: int(sum(L[i]['st'] == b for i in I)) for b in BINS}; A = range(len(L)); say(title, '| letters', len(L), n(A), 'components', len({q['unit'] for q in L}))
    for q, c in zip(L, pmap(_cut, L)): q['cuts'] = c
    V = pmap(_warp, list(A), L); say(f'warped {time.time() - t0:.0f}s')
    for k, j in ((1, 0), (3, 1)): w = [v[j + 2] for v in V]; say(f'k = {k}: valid', n([i for i in A if V[i][j]]), '| redraws', {r: sum(q.get(r, 0) for q in w) for r in sorted({x for q in w for x in q})}, '| joins', sum(bool(v[j] and v[j]['rec']['join']) for v in V))
    ok = [i for i in A if V[i][0] and V[i][1]]; lost = {b: 1 - n(ok)[b] / max(n(A)[b], 1) for b in BINS}; say('letters used', len(ok), n(ok), '| share lost', {b: round(x, 3) for b, x in lost.items()}); g, s = (np.array([L[i][k] for i in ok]) for k in ('unit', 'st')); real = pmap(describe, [(L[i]['K'], i) for i in ok]); R = {}
    for k, j in ((1, 0), (3, 1)):
        R[k] = compare(pmap(describe, [(un(V[i][j]), 100000 * k + i) for i in ok]), real, g, g, s, s, say); say(f"k = {k} ({'GATE: warped vs real' if k == 1 else 'CONTROL: three times the ranges vs real'})")
        for m, v in R[k].items(): say(f'  {m:7s}' + ' | '.join(f'{b} {a:.3f} [{lo:.3f}, {hi:.3f}]' for b, (a, lo, hi) in v.items()))
    if R[3]['mean']['all'][1] <= POWER: v = 'UNINFORMATIVE: the control is not found'
    elif max(lost.values()) > LOST: v = 'UNINFORMATIVE: too many letters without a valid warp'
    else: v = 'PASS' if all(q['all'][0] <= BAR for q in R[1].values()) else 'FAIL'
    say(title, 'VERDICT', v, f'{time.time() - t0:.0f}s'); return dict(verdict=v, auc=R, used=n(ok), lost=lost, warp5=cg5.md5f(W.__file__), gate=cg5.md5f(os.path.abspath(__file__)), records=[dict(name=L[i]['name'], k1=V[i][0] and V[i][0]['rec'], k3=V[i][1] and V[i][1]['rec']) for i in A])
def main(a):
    mode, out = a[0], a[1]; os.makedirs(out, exist_ok=True)
    if mode == 'run':
        assert a[2:4] == [cg5.md5f(W.__file__), cg5.md5f(os.path.abspath(__file__))], 'not the filed files'; assert not os.path.exists(f'{out}/STARTED') and not os.path.exists(f'{out}/GATE.json'), 'the gate runs once'
        open(f'{out}/STARTED', 'w').write(time.strftime('%F %T')); r = gate(W.letters(), out, 'cgen v5-warp mask gate')
    elif mode == 'shapes': import shapes5; r = gate(shapes5.pool(*(int(x) for x in a[2:4] or (900, 45))), out, 'MADE-UP SHAPES, not a result')
    elif mode == 'realreal':
        L = W.letters(); h = np.random.default_rng(3).random(len(L)) < .5; d = pmap(describe, [(q['K'], i) for i, q in enumerate(L)]); g, s = (np.array([q[k] for q in L]) for k in ('unit', 'st')); r = compare([x for x, q in zip(d, h) if q], [x for x, q in zip(d, h) if not q], g[h], g[~h], s[h], s[~h]); print('REAL VS REAL', len(L), {b: int((s == b).sum()) for b in BINS}, 'components', len(set(g)), json.dumps(r))
    json.dump(r, open(f'{out}/GATE.json', 'w'), indent=1, default=float)
if __name__ == '__main__': main(sys.argv[1:])

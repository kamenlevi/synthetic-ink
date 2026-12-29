"""the checker's question (16:34, 4): how much of the paint readers' +.051 follows from the plain BRIGHTNESS difference of the two patches? REPORT-ONLY, no reader runs, no word; a repeat use of the saved scores of the one reading. Fixed before looking:
 per letter, all layers averaged, in units of the window's spread (px.norm_stats):  b = mean on K of own patch - the same of the donor patch (both placed at the same target)
                                                                                    c = contrast, (mean on K - mean on the ring 0..8 px beside K) of own - of donor: brightness that follows the letter's outline
 1 brightness alone as a 'reader': share of letters with b > 0, mean b and c by places (sqrt(letters)), 95 % ends by redrawing places
 2 letter score (mean of the runs that read it) on b, on c, and on both, weighted by places: value left at b = 0 (c = 0), its range, and the share that goes away
 LIMIT: real ink IS brighter here, and our paint is made of exactly that; a score that follows c can be ink. Only a score that follows b and not c, or that is all gone at b = 0 while c adds nothing, would speak for 'brighter papyrus'.
"""
import glob, json, os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, proof3d as P3
A, AS, cg5 = P3.A, P3.AS, P3.cg5; nb = 4000
def feats(pack, pairs):
    cg, px, a2, run = A.frozen(); P3.T3.stem3.add(px, a2); Q = np.load(pairs); PK = {}; st = {}; o = []
    for s, r in zip(Q['set'].tolist(), Q['rows']):
        f, b, j, w, y, x, n, dy, dx, tw, ty, tx = map(int, r); k = (s != 'SEL', f)
        if k not in PK: PK[k] = cg5.Pack(pack, f, 'inner' if s == 'SEL' else 'train')
        P = PK[k]; K = P.pos(np.random.default_rng([8101, f, j]), comp=j, r=cg5.R_APPLY, mode='own')['K'].astype(bool); assert int(K.sum()) == n
        if k + (w,) not in st: D = type('D', (), dict(V=staticmethod(lambda q: P.sv[P.names.index(q)]), P=staticmethod(lambda q: P.pap[P.names.index(q)]))); st[k + (w,)] = px.norm_stats(D, [P.names[w]], {})[0]
        sc = st[k + (w,)][1]; d = AS.sdist(K); ring = (d <= AS.MPX) & ~K; m = lambda a, b_: np.array(P.sv[w][:, a:a + 160, b_:b_ + 160], np.float32).mean(0) / sc; own, don = m(y, x), m(dy, dx); o.append((own[K].mean() - don[K].mean(), (own[K].mean() - own[ring].mean()) - (don[K].mean() - don[ring].mean())))
    return np.array(o), Q
def scores(d, n):
    s, c = np.zeros(n), np.zeros(n); a, b = (P3.VER.index(v) for v in ('tgtink', 'tgtfill'))
    for f in sorted(glob.glob(f'{d}/PROOF__*.npz')): z = np.load(f); s[z['letter']] += z['X'][a] - z['X'][b]; c[z['letter']] += 1
    return np.where(c > 0, s / np.maximum(c, 1), np.nan)
def main(pack, pairs, split, op, or_, out):
    F, Q = feats(pack, pairs); pl, g = np.unique(Q['comp'], return_inverse=True); rng = np.random.default_rng(94); res = {}; print('REPORT-ONLY, no word. Units: window spread.'); pl_n = len(pl)
    for who, y in (('paint-trained, 1,078 letters', scores(op, len(g))), ('real-label, 557 letters', scores(or_, len(g)))):
        k = np.isfinite(y); n = np.bincount(g[k], minlength=pl_n); w0 = 1 / np.sqrt(n[g[k]]); yk, Fk, gk = y[k], F[k], g[k]; B = np.vstack([np.ones(pl_n), rng.multinomial(pl_n, np.full(pl_n, 1 / pl_n), nb)])
        def fit(X):
            R = []
            for m in B: w = w0 * m[gk]; G = (X * w[:, None]).T @ X; R.append(np.linalg.solve(G + 1e-12 * np.eye(X.shape[1]), (X * w[:, None]).T @ yk))
            R = np.array(R); return R[0], np.percentile(R[1:], [2.5, 97.5], 0)
        one = np.ones(len(yk)); wm = lambda v: (lambda r: (r[0], *np.percentile(r[1:], [2.5, 97.5])))(np.array([(w0 * m[gk] * v).sum() / (w0 * m[gk]).sum() for m in B])); f3 = lambda v: f'{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]'; r = dict(value=wm(yk), b=wm(Fk[:, 0]), c=wm(Fk[:, 1])); sd = Fk.std(0); print(f"\n{who}: score {f3(r['value'])}\n  patch brighter than the bare one, b: {f3(r['b'])}, b > 0 in {np.mean(Fk[:, 0] > 0):.0%}; outline contrast c: {f3(r['c'])}, c > 0 in {np.mean(Fk[:, 1] > 0):.0%}; correlation score-b {np.corrcoef(yk, Fk[:, 0])[0, 1]:+.2f}, score-c {np.corrcoef(yk, Fk[:, 1])[0, 1]:+.2f}, b-c {np.corrcoef(Fk.T)[0, 1]:+.2f}")
        for nm, cols in (('b', [0]), ('c', [1]), ('b and c', [0, 1])): v, q = fit(np.c_[one, Fk[:, cols]]); r['fit ' + nm] = (v.tolist(), q.tolist()); print(f"  left when {nm} = 0: {v[0]:+.3f} [{q[0, 0]:+.3f}, {q[1, 0]:+.3f}] ({1 - v[0] / r['value'][0]:.0%} goes away); slope per 1 sd: " + ', '.join(f'{v[1 + i] * sd[c]:+.3f} [{q[0, 1 + i] * sd[c]:+.3f}, {q[1, 1 + i] * sd[c]:+.3f}]' for i, c in enumerate(cols)))
        lo = np.abs(Fk[:, 0]) < np.median(np.abs(Fk[:, 0])); dk = Fk[:, 0] <= 0
        for nm, s in (('letters whose patch is NOT brighter (b <= 0)', dk), ('half with the smallest |b|', lo)):
            w = w0 * s; R = np.array([(w * m[gk] * yk).sum() / max((w * m[gk]).sum(), 1e-9) for m in B]); r[nm] = (float(R[0]), *np.percentile(R[1:], [2.5, 97.5])); print(f'  {nm}, {int(s.sum())} letters: {f3(r[nm])}')
        res[who] = r
    json.dump(res, open(out, 'w'), indent=1, default=float)
if __name__ == '__main__': main(*sys.argv[1:7])

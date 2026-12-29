"""Check A's proposed control, shown on REAL papyrus before v5 is trained. No generator output, no checkpoint, no argus3, CPU. Spots = look 1's held-out blank items (pack_v1), at the old halo r = 8 and at v5's r = 20.
Four real versions of the same hidden region, each against the untouched spot:
  other   another untouched blank spot of the same window, measured in its own surroundings -> FALSE-ALARM test: must stay near .50
  paste   that spot's voxels pasted into this one (check.py's filed control)           -> must be found
  taper4  the same paste, mixed in over the outer 4 px with constant variance           -> a milder defect
  weak    the paste at 10 % of the variance, over the whole region                      -> milder still
Detector: ridge logistic regression on check.py's 17 statistics, leave-one-surface-component-out (SURFCOMP_240, spot's window). CI: bootstrap over components. At r = 8 'untouched' and 'paste' must equal look 1's rows (within 1e-5: look 1 ran on Linux, float32 blurs differ in the 7th digit).
"""
import sys, os, json; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, cv2, cg4, check, read_v41_clean as r; from scipy.stats import rankdata
def auc(a, b): q = rankdata(np.r_[a, b]); return float((q[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / len(a) / len(b))
LOG = [i for i, s in enumerate(check.SC) if 'band' in s or s in ('sd', 'ring_grad')]
def feats(a): a = np.array(a, float); a[:, LOG] = np.log(a[:, LOG] + 1e-6); return a
def logit(X, y, lam=3.0):
    A = np.c_[X, np.ones(len(X))]; R = np.r_[np.full(X.shape[1], lam), 1e-6]; w = np.zeros(A.shape[1]); L = lambda w: np.logaddexp(0, -(2 * y - 1) * (A @ w)).sum() + .5 * (R * w * w).sum()
    for _ in range(50):
        p = 1 / (1 + np.exp(-np.clip(A @ w, -30, 30))); d = np.linalg.solve((A * (p * (1 - p))[:, None]).T @ A + np.diag(R), A.T @ (y - p) - R * w); s = 1.
        while s > 1e-4 and L(w + s * d) > L(w): s /= 2
        w = w + s * d
        if np.abs(s * d).max() < 1e-6: break
    return w
def detect(a, b, g, nb=1000):
    """a, b (n, 17) statistics of two versions of the same spots, g = surface component -> AUC [CI] for 'a is the changed one'; the score of a spot never uses its own component"""
    A, B = feats(a), feats(b); g = np.asarray(g); sa, sb = np.zeros(len(g)), np.zeros(len(g))
    for q in np.unique(g): t = g != q; X = np.r_[A[t], B[t]]; m, s = X.mean(0), X.std(0) + 1e-6; w = logit((X - m) / s, np.r_[np.ones(t.sum()), np.zeros(t.sum())]); sa[~t], sb[~t] = ((A[~t] - m) / s) @ w[:-1], ((B[~t] - m) / s) @ w[:-1]
    u = np.unique(g); by = [np.flatnonzero(g == q) for q in u]; rg = np.random.default_rng(0); bt = [auc(sa[k], sb[k]) for k in (np.concatenate([by[q] for q in rg.integers(0, len(u), len(u))]) for _ in range(nb))]; return [auc(sa, sb), *map(float, np.percentile(bt, [2.5, 97.5]))]
def items(f, rr):
    V = cg4.Pack(f'{r.S}/data/cgen4/pack_v1', 1 - f); out = []
    for ci in check.pick(V, 150, np.random.default_rng([7, f])):
        rng = np.random.default_rng([11, f, ci]); d = V.pos(rng, comp=ci, r=rr, mode='own'); b = d and V.neg(rng, d=d); o = b and V.blank_for(d['M'], rng, 4000, win=b['wi'])
        if not o: continue
        i, y, x = o; M, K = d['M'], d['K']; own, oth = np.array(b['x']), np.array(V.sv[i][:, y:y + cg4.S, x:x + cg4.S]); z = np.zeros((cg4.NL,) + M.shape, np.float32); p = own.copy(); p[:, M] = oth[:, M]; m1, m2 = (q[:, M].mean(1)[:, None, None] for q in (own.astype(float), oth.astype(float)))
        def mix(a): q = own.copy(); v = np.sqrt(1 - a) * (own - m1) + np.sqrt(a) * (oth - m2) + (1 - a) * m1 + a * m2; q[:, M] = np.clip(np.round(v), 0, 255).astype(np.uint8)[:, M]; return q
        al = np.clip(cv2.distanceTransform(M.astype(np.uint8), cv2.DIST_L2, 5) / 5, 0, 1); ms = lambda q: check.measure(q, M, K, z)[1]; out.append((d['st'], r.COMP[b['win']], [ms(own), ms(oth), ms(p), ms(mix(al)), ms(mix(np.full(M.shape, .1)))]))
    return out
if __name__ == '__main__':
    R = {}
    for rr in (8, 20):
        I = {f: items(f, rr) for f in (0, 1)}; same = None
        if rr == 8: same = all(np.allclose(np.array([[q[2][0], q[2][2]] for q in I[f]]), r.load(f'{r.L1}/ROWS_{f}.npz')['sc'][:, [r.V['blank'], r.V['paste']]], rtol=1e-5, atol=1e-5) for f in I); print("r = 8: untouched and paste equal look 1's rows within 1e-5:", same)
        for nm, fs in (('model 0', [0]), ('model 1', [1]), ('pooled', [0, 1])):
            J = [q for f in fs for q in I[f]]; st, g, X = np.array([q[0] for q in J]), np.array([q[1] for q in J]), np.array([q[2] for q in J])
            for b in cg4.BINS + ('all',):
                k = np.arange(len(J)) if b == 'all' else np.flatnonzero(st == b); e = R[f'r{rr}|{nm}|{b}'] = dict(n=len(k), G=len(set(g[k])), **{v: detect(X[k, j], X[k, 0], g[k]) for j, v in enumerate(('other', 'paste', 'taper4', 'weak'), 1)}); print(f'r {rr} {nm:8s}{b:7s} n {len(k):3d} G {e["G"]:2d} |', ' | '.join(f'{v} {e[v][0]:.3f} [{e[v][1]:.3f},{e[v][2]:.3f}]' for v in ('other', 'paste', 'taper4', 'weak')), flush=True)
        R[f'r{rr}_equals_look1'] = same
    json.dump(dict(R, code_md5=cg4.md5f(os.path.abspath(__file__))), open(sys.argv[1], 'w'), indent=1)

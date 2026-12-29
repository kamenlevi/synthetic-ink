"""lab purity est.py: the estimators of PREREG.md on per-letter arrays (shared by sim.py and real.py). Clusters = surface components; percentile bootstrap.
A group G = dict of arrays over its letters: L (n,), Ll (n,K) loose-placement L, S (n,), Sb (n,K) blank-placement S, Sl (n,K) loose-placement S, cl (n,) cluster index 0..C-1."""
import numpy as np
HS = (1.0, 150.0, 500.0)   # addendum A1: same-line band thresholds
D = (48.0, 96.0, 144.0, 192.0); CS = (-1.0, -0.5, 0.0); DLB = 96.0; QS = (0.0, .02, .05, .10, .15, .20); ALPHA = .05
def counts(C, B, rng):
    """B x C cluster multiplicities of a cluster bootstrap"""
    return np.stack([np.bincount(rng.integers(C, size=C), minlength=C) for _ in range(B)]).astype(float) if C else np.zeros((B, 0))
def csum(cl, v, C):
    """per-cluster sums of v (n,) or (n, k) -> (C,) or (C, k)"""
    v = np.asarray(v, float)
    if v.ndim == 1: return np.bincount(cl, weights=v, minlength=C)
    return np.stack([np.bincount(cl, weights=v[:, j], minlength=C) for j in range(v.shape[1])], 1)
def zs(G):
    """z of the letter's S against its own blank placements; z of each blank placement leave-one-out; z of each loose placement against the blank set"""
    Sb = G['Sb']; nb = np.isfinite(Sb).sum(1); m = np.nanmean(Sb, 1); sd = np.nanstd(Sb, 1, ddof=1)
    z = (G['S'] - m) / sd; s1, s2 = np.nansum(Sb, 1), np.nansum(Sb ** 2, 1)
    with np.errstate(all='ignore'):
        mj = (s1[:, None] - Sb) / (nb[:, None] - 1); vj = (s2[:, None] - Sb ** 2 - (nb[:, None] - 1) * mj ** 2) / (nb[:, None] - 2); zb = (Sb - mj) / np.sqrt(vj)
    zl = (G['Sl'] - m[:, None]) / sd[:, None]
    return z, zb, zl
def pmean(ind, valid):
    """share of valid placements where ind holds, per letter"""
    return np.where(valid, ind, 0).sum(1) / np.maximum(valid.sum(1), 1)
def prepare(G):
    """per-letter indicator numerators and null denominators for every estimator"""
    L, Ll = G['L'], G['Ll']; vl = np.isfinite(Ll); z, zb, zl = zs(G); vb = np.isfinite(zb); vls = vl & np.isfinite(zl)
    far = np.stack([L > d for d in D], 1).astype(float); p0 = np.stack([pmean(Ll > d, vl) for d in D], 1)
    sn = np.stack([z < c for c in CS], 1).astype(float); s0 = np.stack([pmean(zb < c, vb) for c in CS], 1)
    ln = np.stack([(L > d) & (z < 0) for d in D], 1).astype(float); l0 = np.stack([pmean((Ll > d) & (zl < 0), vls) for d in D], 1)
    zl0 = np.where(vls, zl, 0).sum(1) / np.maximum(vls.sum(1), 1)
    if 'H' in G: vh = vl & np.isfinite(G['Hl']); hn = np.stack([G['H'] < h for h in HS], 1).astype(float); h0 = np.stack([pmean(G['Hl'] < h, vh) for h in HS], 1)
    else: hn = h0 = np.full((len(L), len(HS)), np.nan)
    return dict(hn=hn, h0=h0, far=far, p0=p0, sn=sn, s0=s0, ln=ln, l0=l0, z=z, zl0=zl0, far96=(L > DLB).astype(float), p096=pmean(Ll > DLB, vl))
def ub(num, den, cl, C, CN, k):
    """min over k sets of the (1 - alpha/k) bootstrap quantile of sum num / sum den; points per set"""
    ns, ds = csum(cl, num, C), csum(cl, den, C)
    with np.errstate(all='ignore'): pt = ns.sum(0) / ds.sum(0); bt = (CN @ ns) / (CN @ ds)
    bt = np.where(np.isfinite(bt), bt, np.inf); q = np.quantile(bt, 1 - ALPHA / k, axis=0)
    return dict(points=[float(x) for x in pt], ubs=[float(x) for x in q], ub=float(min(1.0, np.min(q))), min_point=float(np.nanmin(pt)) if np.isfinite(pt).any() else float('nan'))
def lb(Pn, P0, cl, C, CN, q, qb=None):
    """(P - q) / (P0 - q), point and lower 5 % bootstrap quantile; q a number or (point, boot draws) of a reference group"""
    n_c = csum(cl, np.ones(len(cl)), C); a, b = csum(cl, Pn, C), csum(cl, P0, C)
    with np.errstate(all='ignore'):
        P, Q = a.sum() / n_c.sum(), b.sum() / n_c.sum(); Pb, Qb = (CN @ a) / (CN @ n_c), (CN @ b) / (CN @ n_c)
        qq = q if qb is None else qb; pt = (P - q) / (Q - q); bt = (Pb - qq) / (Qb - qq)
    bt = np.where(np.isfinite(bt), bt, -np.inf)
    return dict(point=float(pt), lb=float(max(0.0, np.quantile(bt, ALPHA))), P=float(P), P0=float(Q))
def farrate(R, cl, C, CN):
    """share of a reference group's letters with L > 96: point and bootstrap draws (same cluster draws)"""
    n_c = csum(cl, np.ones(len(cl)), C); a = csum(cl, R['far96'], C)
    with np.errstate(all='ignore'): return float(a.sum() / n_c.sum()), (CN @ a) / (CN @ n_c)
def mom(R, cl, C, CN):
    """two-view moments: pi/(1-pi) = Cov(far, z) / ((P - P0)(mean z - mean z0)); point and 90 % interval"""
    ok = np.isfinite(R['z']); x, y, x0, y0, c = R['far96'][ok], R['z'][ok], R['p096'][ok], R['zl0'][ok], cl[ok]
    S = [csum(c, v, C) for v in (np.ones(len(x)), x, y, x * y, x0, y0)]
    def f(W):
        n, sx, sy, sxy, sx0, sy0 = [W @ s if W.ndim == 2 else (W * s).sum() for s in S]
        with np.errstate(all='ignore'):
            cov = sxy / n - sx * sy / n ** 2; rr = cov / ((sx / n - sx0 / n) * (sy / n - sy0 / n)); return rr / (1 + rr)
    pt = f(np.ones(C)); bt = f(CN); bt = bt[np.isfinite(bt)]
    return dict(point=float(pt), lo90=float(np.quantile(bt, .05)) if len(bt) else float('nan'), hi90=float(np.quantile(bt, .95)) if len(bt) else float('nan'))
def okS(G):
    """letters the CT estimators can use: finite S and >= 10 blank placements"""
    return np.isfinite(G['S']) & (np.isfinite(G['Sb']).sum(1) >= 10)
def subset(G, m):
    return {k: (v[m] if isinstance(v, np.ndarray) and len(v) == len(m) else v) for k, v in G.items()}
def run(G, CN, C, refs=None):
    """all estimators for one group; refs = {'mid': G_mid, 'strong': G_strong} of the same cell and scroll for the B(q) reference points.
    Spatial estimators (UB_L, LB_L) use every letter with >= 10 loose placements; CT estimators (UB_S, UB_LS, MOM) only the okS letters (DEVIATIONS.md 2)."""
    with np.errstate(all='ignore'): R = prepare(G)
    cl = G['cl']; mS = okS(G); GS = subset(G, mS); o = dict(n=int(len(cl)), clusters=int(len(np.unique(cl))), n_S=int(mS.sum()))
    with np.errstate(all='ignore'): RS = prepare(GS)
    o['UB_L'] = ub(R['far'], R['p0'], cl, C, CN, len(D)); o['UB_H'] = ub(R['hn'], R['h0'], cl, C, CN, len(HS)); o['UB_S'] = ub(RS['sn'], RS['s0'], GS['cl'], C, CN, len(CS)); o['UB_LS'] = ub(RS['ln'], RS['l0'], GS['cl'], C, CN, len(D))
    o['LB_L'] = {f'q={q:.2f}': lb(R['far96'], R['p096'], cl, C, CN, q) for q in QS}
    for nm, Gr in (refs or {}).items():
        with np.errstate(all='ignore'): Rr = prepare(Gr)
        qp, qb = farrate(Rr, Gr['cl'], C, CN); o['LB_L'][f'q=far-rate of {nm} ({qp:.3f})'] = lb(R['far96'], R['p096'], cl, C, CN, qp, qb)
    o['MOM'] = mom(RS, GS['cl'], C, CN) if mS.sum() >= 5 else dict(point=float('nan'), lo90=float('nan'), hi90=float('nan'))
    with np.errstate(all='ignore'):
        o['far96'] = float(R['far96'].mean()); o['null_far96'] = float(R['p096'].mean()); o['mean_zS'] = float(np.nanmean(RS['z'])); o['null_mean_zS_loose'] = float(np.nanmean(RS['zl0']))
    return o

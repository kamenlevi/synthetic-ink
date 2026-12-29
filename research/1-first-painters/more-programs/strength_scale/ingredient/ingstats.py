"""lab ingredient statistics (PF0_INGREDIENT.md s.8). Scores S[reader][version] = array over items (nan = not scored).
A LINE is a per-item difference of two versions (or of two lines); its value = mean over readers of the place-weighted mean
(a place counts by the square root of its items; items averaged within a place). Ranges: one bootstrap over places and readers
(4,000 draws, seed 9401) shared by every line, so a share (ratio) is computed inside each draw on the items both lines have."""
import numpy as np
NB, SEED = 4000, 9401
class Boot:
    def __init__(s, places, nread, nb=NB, seed=SEED):
        s.u, s.g = np.unique(np.asarray(places), return_inverse=True); G = len(s.u); r = np.random.default_rng(seed)
        s.cp = np.concatenate([np.ones((1, G)), np.stack([np.bincount(r.integers(0, G, G), minlength=G) for _ in range(nb)])])        # place counts per draw
        s.cr = np.concatenate([np.ones((1, nread)), r.multinomial(nread, np.full(nread, 1 / nread), nb).astype(float)])               # reader counts per draw
    def level(s, L):
        """L (readers, items) with nan where missing -> value per draw (draw 0 = the point)"""
        R, n = L.shape; G = len(s.u); m = np.full((R, G), np.nan); N = np.zeros(G)
        for p in range(G):
            k = s.g == p; v = L[:, k]; ok = np.isfinite(v).all(0)
            if ok.any(): m[:, p] = v[:, ok].mean(1); N[p] = ok.sum()
        w = np.sqrt(N); have = N > 0; W = s.cp[:, have] * w[have]; num = W @ np.nan_to_num(m[:, have]).T; den = W.sum(1, keepdims=True)
        per = num / np.maximum(den, 1e-12); return (per * s.cr).sum(1) / s.cr.sum(1)
def rng_(v, lv):
    a = (1 - lv) * 100; return float(v[0]), float(np.nanpercentile(v[1:], a)), float(np.nanpercentile(v[1:], 100 - a))
def fmt(r): return f'{r[0]:+.3f} [{r[1]:+.3f}, {r[2]:+.3f}]'
def line(S, a, b):
    """(readers, items) of version a minus version b"""
    return np.stack([S[r][a] - S[r][b] for r in sorted(S)])
def common(*L):
    ok = np.ones(L[0].shape, bool)
    for x in L: ok &= np.isfinite(x)
    ok = ok.all(0); return [np.where(ok[None], x, np.nan) for x in L]
def share(B, num, den):
    """per draw: num / den on the items both have"""
    n, d = common(num, den); vn, vd = B.level(n), B.level(d); return np.where(np.abs(vd) > 1e-9, vn / np.where(np.abs(vd) > 1e-9, vd, 1), np.nan)
def lines_for(S, p, B, base, lv_dec=1 - .025 / 3):
    """one removal p (PF0 amendment 1): NECESSARY decides on NEC - BT (bare twin) at 99.17 %; share = (NEC - BT) / BASE;
    the same-place graft twin GT and the EQ twin are printed beside when scored (report-only)"""
    nec, bt = line(S, 'own', f'rm_{p}'), line(S, 'target', f'bt_{p}'); a, b = common(nec, bt); kill = a - b
    o = dict(nec=rng_(B.level(nec), .975), bare_twin=rng_(B.level(bt), .975), nec_minus_bt=rng_(B.level(kill), lv_dec),
             share=rng_(share(B, kill, base), lv_dec), share_975=rng_(share(B, kill, base), .975))
    r0 = sorted(S)[0]
    if f'gt_{p}' in S[r0]: o['graft_twin_same_place'] = rng_(B.level(line(S, f'gt_{p}', 'ownfill')), .975)
    if f'eq_{p}' in S[r0]: o['eq_twin'] = rng_(B.level(line(S, 'own', f'eq_{p}')), .975)
    if f'gr_{p}' in S[r0]: g, gt = common(line(S, f'gr_{p}', 'ownfill'), line(S, f'gt_{p}', 'ownfill')); o['sufficient_share'] = rng_(share(B, g - gt, base), .975)
    return o
def words(o, base_ok, controls_ok, neg_ok):
    if not (base_ok and controls_ok): return 'NO WORD (a control or the base did not pass)'
    if not neg_ok: return 'OPERATION ARTEFACT: NO WORD UNTIL AUDITED'
    return 'NECESSARY' if o['nec_minus_bt'][1] > 0 else 'NOT SHOWN NECESSARY AT THIS SIZE'
def neg_pass(bt, base):
    """C2 (amendment 1): the bare twin's 97.5 % range takes in 0 AND its half-width is at most BASE's point"""
    return bool(bt[1] <= 0 <= bt[2] and (bt[2] - bt[1]) / 2 <= base[0])
def smallest_visible(base_r, twin_r, z=2.394):
    """50 % power: smallest share s with s * t_base = z * sqrt(s^2 + c^2), c = twin SE / base SE (normal approximation)"""
    se_b = (base_r[2] - base_r[1]) / (2 * 2.241); se_t = (twin_r[2] - twin_r[1]) / (2 * 2.241); t = base_r[0] / max(se_b, 1e-9); c = se_t / max(se_b, 1e-9)
    return float(z * c / np.sqrt(t * t - z * z)) if t > z else float('inf')

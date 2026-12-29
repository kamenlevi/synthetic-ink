"""lab finish INDEPENDENT CHECK (report-only): the deciding numbers of the test rules section 1, recomputed independently, NOT BLIND.
No the painter lab code is imported or copied (no glass33 / rule59 / away3d / proof3d); numpy + scipy only. This lab read rule59.py / away3d.py earlier today.
THREE CONVENTIONS ARE NOT IN THE test rules' TEXT and equal the painter lab's filed code (skeptic2, 16:26), so this checks the painter lab's ARITHMETIC, not its reading of the test rules:
  (1) the place part's small-sample factor me / (me - 1) with t(me - 1) df;
  (2) ADD's seed part with seeds matched by position within each cell, t(k - 1);
  (3) the power formula: the cases .04 / 1.64, 1.64 on the seed part, R's own df in the critical value, the normal approximation, 'the lower decides'.
KNOWN LIMIT: the place part is a delta-method closed form. At few places it runs BELOW the exact 'places redrawn' variance:
  up to 20 % in variance, about 2.2 % in half-width, at 6.2 effective places (exact enumeration, skeptic2). That is ANTI-CONSERVATIVE.
  So at few places, a word within ~2 % of its boundary is read from proof3d (redraws), not from this.

From the text:
- (90) section 1, 'places': strengths pooled, letters equal within a place, a place weighs sqrt(letters).
- (85) section 1: 97.5 % ends, places redrawn and seeds.
- (59) section 2:
  - ADD = a place part with its own t (effective places - 1 df) and a seed part with its own t (seeds - 1 df), added in squares.
  - ADDC = the seed part from each cell's own seeds, with Satterthwaite df.
- (85) item 5: power = the chance that the lower end of [P - .8 R] is above 0 if P truly equals R. Two cases, the lower decides:
  - 'same places hard': the place parts of P and R move together;
  - 'unrelated places': they are independent.
  In both cases the seed parts are independent.

My closed forms, written BEFORE any comparison (G = one group of readers r = (cell c, seed s); V[r, i] = paste - seam of letter i):
- **Weights.** a_p = sqrt(n_p) / sum_q sqrt(n_q); me = 1 / sum_p a_p^2 (effective places).
- **Place means and seed levels.** m[r, p] = mean of V[r, i] over the letters i in place p; level L_r = sum_p a_p m[r, p].
- **Point.** The mean over cells of the mean over the cell's seeds of L_r.
- **Place part.** y_p = the same cell-then-seed mean of m[r, p]; Y = sum_p a_p y_p;
  vp = me / (me - 1) * sum_p a_p^2 (y_p - Y)^2. This is the delta-method variance of the sqrt(n)-weighted mean when places are redrawn with replacement, with a small-sample factor.
- **ADD seed part.** Seeds are matched by their position within each cell (sorted seed numbers). l_j = mean over cells of L_(c, j-th seed); s1 = var(l_j, ddof 1) / k; df k - 1. Equal k per cell.
- **ADDC seed part.** x_c = var(L_(c, s) over s, ddof 1) / (k_c C^2); s2 = sum_c x_c; df = s2^2 / sum_c (x_c^2 / (k_c - 1)).
- **Half-widths.**
  - ADD: sqrt(t(.975, me - 1)^2 vp + t(.975, k - 1)^2 s1)
  - ADDC: sqrt(t(.975, me - 1)^2 vp + t(.975, df)^2 s2)
- **Lines.**
  - P - .8 R and P - R are formed per reader pair (same cell:seed) and letter, then treated as one group.
  - P and R must be paired by cell:seed, and every reader must score every letter (the design (59) covers).
- **Power from R alone,** for g in (.04, 1.64) (same places hard / unrelated places):
  - c = sqrt(t_p^2 g vp + t_s^2 1.64 s);
  - power = Phi((.2 v - c) / sqrt(g vp + 1.64 s)).
  - (s, t_s) = (s2, t(df)) for ADDC, or (s1, t(k - 1)) for ADD.

"""
import json, sys
import numpy as np
from scipy import stats
def _group(V, keys, place):
    """V (readers, letters) without NaN -> dict of the parts"""
    assert not np.isnan(V).any(), 'independent check: every reader must score every letter'
    pl = sorted(set(place.tolist())); gi = np.array([pl.index(x) for x in place]); n = np.bincount(gi, minlength=len(pl)).astype(float)
    a = np.sqrt(n) / np.sqrt(n).sum(); me = 1 / (a ** 2).sum()
    m = np.stack([np.bincount(gi, V[r], minlength=len(pl)) / n for r in range(len(keys))])          # m[r, p]
    L = m @ a                                                                                         # L_r
    cells = sorted({k.split(':')[0] for k in keys}); per = {c: sorted((int(''.join(ch for ch in k.split(':')[1] if ch.isdigit())), r) for r, k in enumerate(keys) if k.split(':')[0] == c) for c in cells}
    k_ = {c: len(v) for c, v in per.items()}; C = len(cells)
    cm = lambda X: np.mean([np.mean([X[r] for _, r in per[c]], 0) for c in cells], 0)               # mean over cells of the mean over the cell's seeds
    v = float(cm(L)); y = cm(m); Y = float(a @ y); vp = me / (me - 1) * float((a ** 2) @ (y - Y) ** 2)
    out = dict(value=v, me=me, vp=vp, places=len(pl))
    if len(set(k_.values())) == 1 and min(k_.values()) >= 2:                                         # ADD: seeds matched by position
        k = min(k_.values()); lj = np.array([np.mean([L[per[c][j][1]] for c in cells]) for j in range(k)]); s1 = float(lj.var(ddof=1) / k)
        out |= dict(s1=s1, df1=k - 1)
    x = np.array([np.var([L[r] for _, r in per[c]], ddof=1) / (k_[c] * C ** 2) for c in cells]); s2 = float(x.sum())
    df2 = s2 ** 2 / max(float((x ** 2 / (np.array([k_[c] for c in cells]) - 1)).sum()), 1e-300)
    return out | dict(s2=s2, df2=df2)
def _hw(g, rule):
    tp = stats.t.ppf(.975, g['me'] - 1)
    if rule == 'ADD': return float(np.sqrt(tp ** 2 * g['vp'] + stats.t.ppf(.975, g['df1']) ** 2 * g['s1'])) if 's1' in g else float('nan')
    return float(np.sqrt(tp ** 2 * g['vp'] + stats.t.ppf(.975, g['df2']) ** 2 * g['s2']))
def _power(g, rule):
    if rule == 'ADD' and 's1' not in g: return [float('nan')] * 2
    s, ts = (g['s1'], stats.t.ppf(.975, g['df1'])) if rule == 'ADD' else (g['s2'], stats.t.ppf(.975, g['df2'])); tp = stats.t.ppf(.975, g['me'] - 1)
    return [float(stats.norm.cdf((.2 * g['value'] - np.sqrt(tp ** 2 * k * g['vp'] + ts ** 2 * 1.64 * s)) / np.sqrt(k * g['vp'] + 1.64 * s))) for k in (.04, 1.64)]
def lines(Z):
    """Z: a FINISH_IN (dict-like). -> {'R'|'P'|'T'|'D': {value, ADD: [v, lo, hi], ADDC: [...], me, ...}, 'power': {ADD: [same, unrelated], ADDC: [...]}}"""
    kP, kR = [str(x) for x in Z['P_key']], [str(x) for x in Z['R_key']]; assert sorted(kP) == sorted(kR), 'independent check: P and R must be paired by cell:seed'
    oP = [kP.index(k) for k in kR]; place = np.asarray(Z['place']).astype(str)
    VR = np.asarray(Z['R_paste'], float) - np.asarray(Z['R_seam'], float); VP = (np.asarray(Z['P_paste'], float) - np.asarray(Z['P_seam'], float))[oP]
    O = {}
    for nm, V in (('R', VR), ('P', VP), ('T', VP - .8 * VR), ('D', VP - VR)):
        g = _group(V, kR, place); O[nm] = g | {r: [g['value'], g['value'] - _hw(g, r), g['value'] + _hw(g, r)] for r in ('ADD', 'ADDC')}
    O['power'] = {r: _power(O['R'], r) for r in ('ADD', 'ADDC')}; return O
if __name__ == '__main__':
    Z = np.load(sys.argv[1], allow_pickle=False); O = lines(Z); f = lambda r: f'{r[0]:+.4f} [{r[1]:+.4f}, {r[2]:+.4f}]'
    for nm in ('R', 'P', 'T', 'D'): print(f"{nm}: ADD {f(O[nm]['ADD'])} | ADDC {f(O[nm]['ADDC'])} | {O[nm]['me']:.2f} effective places")
    print('power (same / unrelated):', json.dumps({r: [round(x, 4) for x in v] for r, v in O['power'].items()}))

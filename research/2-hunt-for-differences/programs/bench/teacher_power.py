"""
FROM STAGE0_crops.npz (the painter lab's stage-0 reading: 0814, today's readers at .068 'full' and the quarter readers at .017, 2 cells x 2 seeds,
320 crops a cell, all readers on both paints, paired by crop and seed):
  TEACHER    = 1/2 [(full - q_on_full) + (f_on_quarter - quarter)]   full-paint readers minus quarter-paint readers, on each paint
  VISIBILITY = 1/2 [(full - f_on_quarter) + (q_on_full - quarter)]   full paint minus quarter paint, for each reader set
Both are replayed first with gate4.add (the painter lab's +.012 [+.005, +.020] and +.061 [+.050, +.071]); stop if not.
PROJECTION to a 0211 round: 2 folds, P places a fold, S seeds a fold, the same variance per place and per seed as this 0814 TEACHER line
(UNKNOWN for 0211 3D). gate4.add's parts, per cell: place part Vp (bootstrap, x e/(e-1)) scaled by e / e', e' = P x (e / k) from 0814;
seed part = variance of seed means / S. Then hw = sqrt(t(dp)^2 vp + t(ds)^2 vs), se = sqrt(vp + vs), as gate4.add.
THE SEED PART RESTS ON 2 df (2 seeds in each of 2 cells): its upper 80 % bound is 4.5x the estimate; both are printed.
RULES: the painter lab's BETTER TEACHER = lower end > 0 -> d80 = hw + z.80 se. With the +.01 size rule kept ((89) 2.1): d80 = max(hw, .01) + z.80 se.
CASE (c), DIFFERENT RECIPES: stage 0's two reader sets differ only in strength and share seed numbers, so their seed noise largely cancels.
Two different recipes (DECOY against today's) may not: case (c) takes each reader set's OWN seed variance (today's 8 XS readers, 4 seeds a
cell, from lab bench's re-read BENCH3D_L3.npz) and NO pairing benefit: seed variance of the contrast = 2 x single-arm. The place part stays
as measured (both read the same crops); it may also be larger for different recipes, which nothing here can measure.
CASE (d), added after the skeptic (19:3x): as (c), with the place part x2. Under the checker's rule 4b, versions are compared at EQUAL strength, and the
skeptic estimates the contrast's place part there at 1.5-2.4x stage 0's (where half the reading is on the weak paint). Projections assume
about 16 crops a place (as here: 320 crops / ~20 places); a fixed 320 crops a fold at 40 places is optimistic by ~1.5x in place variance.
"""
import sys
import numpy as np
from scipy import stats
sys.path.insert(0, 'LABS/first_painters/code/proxy4/next'); import gate4 as G

Z = np.load(sys.argv[1]); C = (0, 1)
T = [(Z[f'full_{c}'] - Z[f'q_on_full_{c}'] + Z[f'f_on_quarter_{c}'] - Z[f'quarter_{c}']) / 2 for c in C]
V = [(Z[f'full_{c}'] - Z[f'f_on_quarter_{c}'] + Z[f'q_on_full_{c}'] - Z[f'quarter_{c}']) / 2 for c in C]
g = [Z[f'g{c}'] for c in C]
ln = lambda v: f'{v[0]:+.4f} [{v[0] - v[1]:+.4f}, {v[0] + v[1]:+.4f}]'
t, v = G.add(T, g), G.add(V, g)
print('SIZE OF THE TEACHER LINE (FILING_TEACHER.md deca0e06), report-only, before any 0211 number. 0814 painted crops, not real ink.')
print(f'REPLAY from {sys.argv[1]}: TEACHER {ln(t)} | VISIBILITY {ln(v)} (PAINTERS: +.012 [+.005, +.020], +.061 [+.050, +.071])')
assert abs(t[0] - .012) < .0006 and abs(t[0] - t[1] - .005) < .0006 and abs(t[0] + t[1] - .020) < .0006, 'TEACHER does not replay'
assert abs(v[0] - .061) < .0006 and abs(v[0] - v[1] - .050) < .0006 and abs(v[0] + v[1] - .071) < .0006, 'VISIBILITY does not replay'


def parts(X, gg):
    """gate4.add's place and seed parts for one cell, as in its code: Vp (bootstrap of the place-weighted mean, x e/(e-1)), e, k, s2"""
    u = X.mean(0); gi = np.unique(gg, return_inverse=True)[1]; k = gi.max() + 1; w = np.random.default_rng(4).integers(0, k, (2000, k))
    s, c = np.bincount(gi, u), np.bincount(gi); e = c.sum() ** 2 / (c ** 2).sum()
    return (s[w].sum(1) / c[w].sum(1)).var() * e / (e - 1), e, k, X.mean(1).var(ddof=1)


Pt = [parts(X, gg) for X, gg in zip(T, g)]
for c, (vp, e, k, s2) in zip(C, Pt):
    print(f'  cell {c}: {k} places (effective {e:.1f}), place part of the cell mean {vp ** .5:.4f} (sd), seed means {T[c].mean(1).round(4).tolist()}, seed sd {s2 ** .5:.4f}')
# check: the parts rebuild gate4.add's half-width on the 0814 data itself
n = len(Pt); vp0 = sum(p[0] for p in Pt) / n ** 2; vs0 = sum(p[3] / 2 for p in Pt) / n ** 2
hw0 = (stats.t.ppf(.975, sum(p[1] - 1 for p in Pt)) ** 2 * vp0 + stats.t.ppf(.975, sum(2 - 1 for _ in Pt)) ** 2 * vs0) ** .5
assert abs(hw0 - t[1]) < 1e-9, (hw0, t[1]); print(f'  parts rebuild the half-width {hw0:.4f} exactly; seed part {stats.t.ppf(.975, 2) ** 2 * vs0 / hw0 ** 2:.0%} of its square')

z8 = stats.norm.ppf(.8); s2m = np.mean([p[3] for p in Pt]); up = 2 / stats.chi2.ppf(.2, 2)
print(f'\nPROJECTION to a 0211 round, 2 folds; ASSUMES 0211 3D varies per place and per seed like this 0814 line. Seed variance: estimate {s2m ** .5:.4f} sd,'
      f' upper 80 % bound x{up:.1f} (2 df). d80 = smallest true TEACHER difference called BETTER 80 % of the time. P(false BETTER | true 0) beside.')
CASES = [('(a) seed variance as estimated', s2m, 1.), (f'(b) seed variance at its upper 80 % bound (x{up:.1f})', s2m * up, 1.)]
if len(sys.argv) > 2:
    B = np.load(sys.argv[2]); sm = []
    for cr, cd in (('1B', '1A'), ('1A', '1B')):
        ks = sorted({k.split('__', 2)[2] for k in B.files if k.startswith(f'painted__{cd}__T3__XS__{cr}__')})
        sm.append(np.var([(B[f'painted__{cd}__{k}'] - B[f'bare__{cd}__{k}']).mean() for k in ks], ddof=1)); print(f'  single arm, {cr} readers on {cd}: {len(ks)} seeds, seed sd {sm[-1] ** .5:.4f}')
    s1 = float(np.mean(sm)); CASES.append((f'(c) different recipes, no pairing: 2 x single-arm seed variance ({2 * s1 / s2m:.1f}x the estimate)', 2 * s1, 1.))
    CASES.append(('(d) as (c), place part x2 (equal-strength recipes under rule 4b)', 2 * s1, 2.))
for tag, sv, fp in CASES:
    print(f'  {tag}:')
    for S in (4, 8):
        for P in (10, 15, 20, 30, 40, 60, 80):
            vp = fp * sum(p[0] * p[1] / (P * p[1] / p[2]) for p in Pt) / n ** 2; vs = sum(sv / S for _ in Pt) / n ** 2
            ep = P * np.mean([p[1] / p[2] for p in Pt]); hw = (stats.t.ppf(.975, n * (ep - 1)) ** 2 * vp + stats.t.ppf(.975, n * (S - 1)) ** 2 * vs) ** .5; se = (vp + vs) ** .5
            pb = lambda d: stats.norm.cdf((d - hw) / se); ps = lambda d: stats.norm.cdf((d - max(hw, .01)) / se)
            print(f'    {S} seeds, {P:2d} places a fold: half-width {hw:.4f} | lower end > 0: d80 {hw + z8 * se:.4f}, P(BETTER | +.005 .010 .012 .020) {pb(.005):.2f} {pb(.01):.2f} {pb(.012):.2f} {pb(.02):.2f}, false {pb(0):.3f}'
                  f' | with the +.01 size rule: d80 {max(hw, .01) + z8 * se:.4f}, P(+.012) {ps(.012):.2f} | NO WORSE (lower > -.01) at true 0: {stats.norm.cdf((.01 - hw) / se):.2f}')

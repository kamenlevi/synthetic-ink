"""Power of a V2 look of PLAN_TEACHING_PAINTER step 3 at one-sided 99.2 % (the judge (56), (56a)). Uses only V2's published counts (586 letters: 307 faint, 232 mid, 47 strong; 106 places); letters are dealt to places at random with uneven sizes. Nothing of V2 is opened.
Noise as fitted to option A's blind check (NOISE_ADDENDUM, power_fix.py): letter by run .0815, place by run .0235, an arm-by-place effect .052 that more seeds do not shrink, a shift of every whole run G = .055 (25 % level) or .075 (10 % level), .033 (middle). Every one of the 4 cells x k seeds readers scores all letters. Bootstrap as in the read: places and seeds redrawn together.
SMALL-SAMPLE RULE (proposed for every V2 look): variance = places (bootstrap over places, seeds fixed) + seeds (variance of the k seed means / k); bound = value - t(99.2 %, Satterthwaite's degrees of freedom) x its root. The plain bootstrap redraws 3 seeds among themselves and is too narrow.
"""
import sys, numpy as np; from scipy import stats; n = int(sys.argv[1]) if len(sys.argv) > 1 else 400; MIX = np.array([.45, .35, .20]); CNT = (307, 232, 47); Z = [.8, 99.2]; NB = 600
def ground(r, share):
    p = r.lognormal(0, .8, 106); b = np.repeat([0, 1, 2], CNT); g = r.choice(106, len(b), p=p / p.sum()); keep = np.isin(g, r.permutation(106)[:round(106 * share)]); return b[keep], g[keep]
def world(r, k, G, gap, share):
    b, g = ground(r, share); u, g = np.unique(g, return_inverse=True); m = len(u); one = np.zeros((3, m, len(b))); one[b, g, np.arange(len(b))] = 1; N = one.sum(2); d = np.zeros((k, 3, m))
    for a, s in ((gap, 1), (0., -1)):
        fx = r.normal(0, .052, m)
        for c in range(4):
            for j in range(k): v = a + r.normal(0, G) + (fx + r.normal(0, .0235, m))[g] + r.normal(0, .0815, len(b)); d[j] += s * (one @ v) / 4
    f = lambda w, q: (MIX * ((np.einsum('bm,bj,jcm->bc', w, q, d)) / (w @ N.T))).sum(1); w0, q0 = np.ones((1, m)), np.full((1, k), 1 / k); w = np.stack([np.bincount(r.integers(0, m, m), minlength=m) for _ in range(NB)]).astype(float); q = r.multinomial(k, np.full(k, 1 / k), NB) / k; z = f(w, q); v = f(w0, q0)[0]; zp = f(w, np.full((NB, k), 1 / k)); s = np.array([f(w0, np.eye(k)[j:j + 1])[0] for j in range(k)]); vp, vs = np.nanvar(zp), s.var(ddof=1) / k; df = (vp + vs) ** 2 / (vp ** 2 / (m - 1) + vs ** 2 / (k - 1)); return v, np.nanpercentile(z, Z[0]), np.nanstd(z), v - stats.t.ppf(.992, df) * np.sqrt(vp + vs)
if __name__ == '__main__':
    print(f'{n} made-up worlds a row; every claim at one-sided 99.2 %; a pair of arms, 4 cells each')
    for share in (1., .75):
        for G in (.033, .055, .075):
            for k in (3, 4, 5, 8):
                T = {e: np.array([world(np.random.default_rng([562, i, k, int(1000 * G), int(100 * share), int(1000 * e)]), k, G, e, share) for i in range(n)]) for e in (0., .03, .05, .08, .12)}; z = T[0.]; print(f'places kept {share:.0%}, G {G}, {k} seeds: called > 0 with no true gap: plain {(z[:, 1] > 0).mean():.1%}, SMALL-SAMPLE RULE {(z[:, 3] > 0).mean():.1%} | found by the rule at a true gap of ' + ', '.join(f'{100 * e:.0f}: {(T[e][:, 3] > 0).mean():.0%}' for e in (.03, .05, .08, .12)) + f' | truly 1:1: mark -4 passed {(z[:, 3] > -.04).mean():.0%}, mark -1.5 {(z[:, 3] > -.015).mean():.0%}', flush=True)

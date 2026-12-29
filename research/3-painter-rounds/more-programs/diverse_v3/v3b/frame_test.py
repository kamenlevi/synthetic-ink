"""lab diverse frame_test.py ((300a) 2: which surface does REAL ink follow, and at which shift?). Replaces superseded/fj_derive.py, whose planted controls showed 0 % power (it compared half-mean profiles on a third frame).
Written, with its rule and controls, BEFORE the unbiased real profiles exist. It never reads the real ink rise in 'controls' mode.
DATA per real training letter: p(z) = log mean CT over K, letter minus a bare site that did NOT help pick the surface (17 absolute layers); E3 = disjoint-picked surface s; E4 = the ring-height surface the painter uses today (filed 'depth' record).
FIT. Template t(z) = v2's mean log rise per layer (.036, .057, .068, .058 at offsets -1..+2) placed at round(F) + j, layers off the box lost, demeaned over the 17 layers (so a letter-wide brightness offset cannot count). Pooled least squares: a = sum t p / sum t^2; gain G = (sum t p)^2 / sum t^2 if a > 0, else 0.
  F in {E3, E4}, j = -4..+4. Letters need both surfaces. Place bootstrap, 1000 draws, seed 59.
RULE, per side (A on P4B, B on P4A), BOTH sides needed for a word:
  D1 ink: a at the best (F, j) has a 95 % interval above 0, and the placebo (bare minus bare) at the same (F, j) has an interval that includes 0 and |a| < half the letters';
  D2 frame: the best E3 fit gains more than the best E4 fit in >= 95 % of draws -> 'E3'; in <= 5 % -> 'E4'; else 'undecided';
  D3 shift: >= 90 % of draws put the winner's best j within +-1 of the full-half j.
  E3 on both sides with D1 + D3 -> v3b is re-filed with those j. E4 on both sides with D1 + D3 -> today's surface is right, v3b is WITHDRAWN. Anything else -> not shown, v3b stays ungraded.
CONTROLS: planted ink in REAL bare-minus-bare noise (N2 - N1 of the filed letters = 2 (prof - prof_mn)) at each letter's own E3 or E4.
"""
import sys, json, numpy as np
LB = 'LABS/'; T4 = (.036, .057, .068, .058); JS = np.arange(-4, 5); NB = 1000; FILED = {'A': f'{LB}/p4mirror/big/T_P4_VC_P4B.json', 'B': f'{LB}/fe3host/out/T_P4_VC_P4A.json'}
def tmpl(F, j, raw=False):
    n = len(F); t = np.zeros((n, 17)); b = np.rint(F).astype(int) + j
    for o, a in zip((-1, 0, 1, 2), T4): z = b + o; g = (z >= 0) & (z < 17); t[np.flatnonzero(g), z[g]] = a
    return t if raw else t - t.mean(1, keepdims=True)
def test(p, pl, E3, E4, place, C=None):
    u, g = np.unique(place, return_inverse=True); C = np.random.default_rng(59).multinomial(len(u), np.ones(len(u)) / len(u), NB) if C is None else C; full = np.ones((1, len(u)), int); r = {}
    def sums(x, F):
        out = np.zeros((len(JS), 2, len(u)))
        for i, j in enumerate(JS): t = tmpl(F, j); out[i, 0] = np.bincount(g, (t * x).sum(1), len(u)); out[i, 1] = np.bincount(g, (t * t).sum(1), len(u))
        return out
    S = {f: sums(p, F) for f, F in (('E3', E3), ('E4', E4))}; ev = lambda s, W: ((s[:, 0] @ W.T), (s[:, 1] @ W.T)); G = {}
    for f in S:
        n, d = ev(S[f], full); nb, db = ev(S[f], C); G[f] = (np.where(n > 0, n ** 2 / d, 0)[:, 0], np.where(nb > 0, nb ** 2 / db, 0), nb / db, (n / d)[:, 0])
    w = max(G, key=lambda f: G[f][0].max()); b = int(G[w][0].argmax()); ab = np.percentile(G[w][2][b], [2.5, 97.5]); beat = float((G['E3'][1].max(0) > G['E4'][1].max(0)).mean()); near = float((abs(JS[G[w][1].argmax(0)] - JS[b]) <= 1).mean())
    q = sums(pl, dict(E3=E3, E4=E4)[w]); n, d = ev(q, full); nb, db = ev(q, C); pa = float((n / d)[b, 0]); pi = np.percentile((nb / db)[b], [2.5, 97.5]); a = float(G[w][3][b])
    r = dict(win=w, j=int(JS[b]), a=a, a95=ab.tolist(), plac=pa, plac95=pi.tolist(), beat=beat, near=near, jE3=int(JS[G['E3'][0].argmax()]), jE4=int(JS[G['E4'][0].argmax()]), aE3=float(G['E3'][3][G['E3'][0].argmax()]), aE4=float(G['E4'][3][G['E4'][0].argmax()]))
    r.update(D1=bool(ab[0] > 0 and pi[0] <= 0 <= pi[1] and abs(pa) < a / 2), D2='E3' if beat >= .95 else 'E4' if beat <= .05 else 'undecided', D3=near >= .9); r['word'] = r['D2'] if r['D1'] and r['D3'] and r['D2'] == w else 'not shown'; return r
def filed(side):
    J = json.load(open(FILED[side])); L = [o for o in J['depth'] if o.get('prof_mn') is not None and o['E4'] is not None and o['E3'] is not None]; N = np.array([2 * (np.asarray(o['prof'], float) - np.asarray(o['prof_mn'], float)) for o in L]); k = np.isfinite(N).all(1)
    return N[k], np.array([o['E3'] for o in L], float)[k], np.array([o['E4'] for o in L], float)[k], np.array([o['place'] for o in L])[k], len(J['depth'])
if __name__ == '__main__':
    if sys.argv[1] == 'controls':
        for s in 'AB':
            N, E3, E4, pl, n0 = filed(s); u = np.unique(pl); ix = [np.flatnonzero(pl == x) for x in u]; print(f'{s}: {len(N)} of {n0} letters, {len(u)} places; |E3 - E4| <= 1 on {(abs(np.rint(E3) - np.rint(E4)) <= 1).mean():.2f}; noise SD per layer {N.std(0).mean():.2f}')
            for nm, F, j, a in (('E3 +1 a 1', E3, 1, 1.), ('E3 +1 a .5', E3, 1, .5), ('E3 +1 a .25', E3, 1, .25), ('E4 0 a 1', E4, 0, 1.), ('E4 0 a .5', E4, 0, .5), ('E4 0 a .25', E4, 0, .25), ('no ink', E3, 0, 0.)):
                D = []
                for q in range(60):
                    r = np.random.default_rng([300, q]); ch = r.integers(0, len(u), len(u)); ii = np.concatenate([ix[c] for c in ch]); sg = r.choice([-1, 1], len(ii))[:, None]          # noise: places resampled, random sign per letter (N2 - N1 has no preferred sign)
                    lab = np.repeat(np.arange(len(u)), [len(ix[c]) for c in ch]); pb = r.permutation(len(ii)); D.append(test(N[ii] * sg + a * tmpl(F[ii], j, True), (N[ii] * sg)[pb], E3[ii], E4[ii], lab))
                w = [d['word'] for d in D]; print(f"  truth {nm:12s}: word E3 {w.count('E3') / 60:.2f}  E4 {w.count('E4') / 60:.2f}  not shown {w.count('not shown') / 60:.2f} | median a {np.median([d['a'] for d in D]):.2f}, median j {np.median([d['j'] for d in D]):+.0f}, D1 {np.mean([d['D1'] for d in D]):.2f}", flush=True)
    else:
        for s, f in zip('AB', sys.argv[2:4]): Z = np.load(f); print(s, len(Z['p']), json.dumps(test(Z['p'], Z['pl'], Z['E3'], Z['E4'], Z['place'])))

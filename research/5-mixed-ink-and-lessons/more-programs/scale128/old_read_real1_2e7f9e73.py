"""read_real1.py (lab scale128): the test page, the two words about the AMOUNT of real ink, in a fixed order: first all of it against today (HELPS), and only if that holds, all of it against a quarter (STILL CLIMBING). So each keeps its full 95 %. Reads one table that the judge makes (lab reader0211's own measure on fresh windows of 0814): npz with
  auc    readers x places: how often a letter px scores above a bare px of the same window
  reader names '<ARM>|<START>' (ARM = PUB, R4, RALL, RALLP; beside: PUBR, argus3 ...), place, seg (each place's piece)
  read TABLE.npz    the curve and the word | test   how often each word is wrong or found, on made-up numbers (no scan, no score)"""
import sys, numpy as np
from scipy.stats import t as T
STARTS = (511, 512, 513); CURVE = ('PUB', 'R4', 'RALL', 'RALLP'); GAIN = .01
def gap(A, B, seg, arms):
    """A, B: starts x places of two arms. Mean difference and its 95 % half width: the larger error of places and of whole pieces, plus the starts' own (the larger of this pair's and the pooled one of all arms), degrees of freedom by Welch-Satterthwaite, as in kill3.py"""
    D = A - B; d = D.mean(0); P = len(d); e1 = d.var(ddof=1) / P; g = sorted(set(seg)); G = len(g); r = d - d.mean(); e2 = sum(r[seg == k].sum() ** 2 for k in g) / P ** 2 * G / (G - 1); E, dE = (e2, G - 1) if e2 > e1 else (e1, P - 1)
    M = np.array([x.mean(1) for x in arms]); e = M - M.mean(1, keepdims=True) - M.mean(0) + M.mean(); S = M.shape[1]; pool = 2 * float((e ** 2).sum() / ((len(M) - 1) * (S - 1))); own = float(D.mean(1).var(ddof=1)); v, dv = (own, S - 1) if own > pool else (pool, (len(M) - 1) * (S - 1)); v /= S
    df = (E + v) ** 2 / (E ** 2 / dE + v ** 2 / dv); return float(D.mean()), float(T.ppf(.975, df)) * float(np.sqrt(E + v))
def words(first, last):
    """first = all against today, last = all against a quarter, each (difference, half width)"""
    a = 'MORE REAL INK HELPS' if first[0] - first[1] > 0 else 'NOT SHOWN THAT MORE REAL INK HELPS'; b = 'FLAT BY NOW: THE AMOUNT IS NOT THE LIMIT HERE' if last[0] + last[1] < GAIN else 'NOT SETTLED' if last[0] - last[1] <= 0 else 'STILL CLIMBING AT THE END' if a[0] == 'M' else 'NOT SETTLED (all beats a quarter, but not today)'; return a, b
def cmd_read(f):
    Z = np.load(f); R = Z['reader'].astype(str).tolist(); X, seg = Z['auc'], Z['seg'].astype(str); pl = Z['place'].astype(str); g = lambda a: np.array([X[R.index(f'{a}|{s}')] for s in STARTS]) if all(f'{a}|{s}' in R for s in STARTS) else None; V = {a: g(a) for a in CURVE}; V = {a: v for a, v in V.items() if v is not None}
    np.isfinite(X).all() and len(set(pl)) == len(pl) or sys.exit('REFUSED: a value is missing, or a place comes twice'); print(f'{len(pl)} fresh places on {len(set(seg))} pieces of 0814; how often a letter px beats a bare px of its window (.5 = guessing)')
    for a, v in V.items(): print(f'   {a:6s} {v.mean():.4f}   starts {np.round(v.mean(1), 4).tolist()}')
    for r in (r for r in R if r.split('|')[0] not in CURVE): print(f'   beside, no word: {r} {X[R.index(r)].mean():.4f}')
    if len(set(pl)) < 60 or len(set(seg)) < 8: print('TOO FEW PLACES FOR A WORD (60 on 8 pieces were filed)'); return None
    if not {'PUB', 'R4', 'RALL'} <= set(V): print('NOT TESTED: today, a quarter or all is missing at a start'); return None
    arms = list(V.values()); f, l = gap(V['RALL'], V['PUB'], seg, arms), gap(V['RALL'], V['R4'], seg, arms); w = words(f, l); m, h = l
    for t, q, x in (('all minus today', f, w[0]), ('all minus a quarter of the new papyrus', l, w[1])): print(f'\n{t}: {q[0]:+.4f} [{q[0] - q[1]:+.4f}, {q[0] + q[1]:+.4f}]\nWORD: {x}')
    [print(f'   {t} with one piece left out:', o := {str(k): round(float((V['RALL'] - V[b]).mean(0)[seg != k].mean()), 4) for k in sorted(set(seg))}, 'ONE PIECE CARRIES IT' if g and min(o.values()) <= 0 else '') for t, b, g in (('all minus today', 'PUB', w[0][0] == 'M'), ('all minus a quarter', 'R4', w[1][0] == 'S'))]
    for a, b in (('R4', 'PUB'), ('RALLP', 'RALL')):
        if a in V and b in V: q, k = gap(V[a], V[b], seg, arms); print(f'   beside, no word: {a} - {b} {q:+.4f} [{q - k:+.4f}, {q + k:+.4f}]')
    return m, h, w
def fake(r, gains, P, G, sp=.05, sg=.015, ss=.008, base=.65):
    """made-up AUCs: every arm x place its own quirk (sd sp), every arm x piece too (sg), every training its own luck (ss, moving all places together) and .03 a place"""
    seg = r.integers(0, G, P); seg[:G] = np.arange(G); return seg.astype(str), [base + g + r.normal(0, sp / np.sqrt(2), P) + r.normal(0, sg / np.sqrt(2), G)[seg] + r.normal(0, ss, (3, 1)) + r.normal(0, .03, (3, P)) for g in gains]
def cmd_test():
    ok = []; say = lambda t, c: (ok.append(bool(c)), print('PASS' if c else 'FAIL', t))
    print('made-up numbers, 3 starts; GUESSED noise: a place differs by .05 between two arms, a piece by .015, a training by .008')
    dose = np.log2([1, 2.1, 5.4, 5.4])
    for P, G in ((60, 8), (100, 10)):
        for g in (0., .005, .01, .015, .02, .03):
            r = np.random.default_rng([893980, P, int(g * 1000)]); w = []
            for _ in range(1500): seg, A = fake(r, g * dose, P, G); w.append(words(gap(A[2], A[0], seg, A), gap(A[2], A[1], seg, A)))
            a, c, e = np.mean([q[0][0] == 'M' for q in w]), np.mean([q[1][0] == 'S' for q in w]), np.mean([q[1][0] == 'F' for q in w]); print(f'   {P} places on {G} pieces, {g:+.3f} for every doubling (all minus today {g * dose[2]:+.3f}, all minus a quarter {g * (dose[2] - dose[1]):+.3f}): helps {a:.3f}, still climbing {c:.3f}, flat by now {e:.3f}')
            if g == 0: say(f'nothing helps -> any false good word in at most 4 % of tries ({np.mean([q[0][0] == "M" or q[1][0] == "S" for q in w]):.3f})', np.mean([q[0][0] == 'M' or q[1][0] == 'S' for q in w]) <= .04)
            if g == .01: say(f'a climb of +.01 a doubling is called flat in at most 2.5 % of tries ({e:.3f})', e <= .025)
    for _ in [0]:                                                               # helps at first, then nothing more
        r = np.random.default_rng(893981); w = []
        for _ in range(1500): seg, A = fake(r, (0, .04, .04, .04), 100, 10); w.append(words(gap(A[2], A[0], seg, A), gap(A[2], A[1], seg, A)))
        c = np.mean([q[1][0] == 'S' for q in w]); print(f'   +.04 by a quarter, then nothing: helps {np.mean([q[0][0] == "M" for q in w]):.3f}, still climbing {c:.3f}, flat by now {np.mean([q[1][0] == "F" for q in w]):.3f}'); say(f'a curve that has flattened is called climbing in at most 4 % of tries ({c:.3f})', c <= .04)
    import tempfile, os; d = tempfile.mkdtemp(dir=os.environ.get('TMPD')); r = np.random.default_rng(3); seg, A = fake(r, (0., .03, .08, .09), 80, 9); np.savez(f'{d}/t.npz', auc=np.concatenate(A), reader=np.array([f'{a}|{s}' for a in CURVE for s in STARTS]), place=np.array([f'p{i}' for i in range(80)]), seg=seg); o = cmd_read(f'{d}/t.npz'); say('planted gains of +.08 and +.05 are found and printed', o and o[2] == ('MORE REAL INK HELPS', 'STILL CLIMBING AT THE END') and abs(o[0] - .05) < .03)
    np.savez(f'{d}/u.npz', auc=np.concatenate(A)[:, :40], reader=np.array([f'{a}|{s}' for a in CURVE for s in STARTS]), place=np.array([f'p{i}' for i in range(40)]), seg=seg[:40]); say('40 places -> no word', cmd_read(f'{d}/u.npz') is None); print(f'{sum(ok)} of {len(ok)} PASS'); sys.exit(0 if all(ok) else 1)
if __name__ == '__main__': dict(read=cmd_read, test=cmd_test)[sys.argv[1]](*sys.argv[2:])

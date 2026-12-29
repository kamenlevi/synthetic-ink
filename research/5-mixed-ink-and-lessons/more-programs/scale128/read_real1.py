"""read_real1.py (lab scale128): the test page, version 2: the words about MORE REAL PAPYRUS. First all of it against today (HELPS). Only if that holds, two more, each at its full 95 %: with its letters against without them (IT IS THE LETTERS), and the new bare papyrus alone against today (BARE PAPYRUS HELPS). If both of these are nothing, the first is nothing too, so the first test guards the pair (closed testing). Reads one table that the judge makes (lab reader0211's own measure on fresh windows of 0814): npz with
  auc    readers x places: how often a letter px scores above a bare px of the same window
  reader names '<ARM>|<START>' (ARM = PUB, RBARE, RALL, RALLP; beside: PUBR, argus3 ...), place, seg (each place's piece)
  read TABLE.npz    the arms and the words | test   how often each word is wrong or found, on made-up numbers (no scan, no score)"""
import sys, numpy as np
from scipy.stats import t as T
STARTS = (511, 512, 513); CURVE = ('PUB', 'RBARE', 'RALL', 'RALLP'); LETTERS, BARE = np.log2(2.4), np.log2(3.1)          # doublings of letters and of bare papyrus from today to all (the judge's count of 22 Dec 03:25:46)
def gap(A, B, seg, arms):
    """A, B: starts x places of two arms. Mean difference and its 95 % half width: the larger error of places and of whole pieces, plus the starts' own (the larger of this pair's and the pooled one of all arms), degrees of freedom by Welch-Satterthwaite, as in kill3.py"""
    D = A - B; d = D.mean(0); P = len(d); e1 = d.var(ddof=1) / P; g = sorted(set(seg)); G = len(g); r = d - d.mean(); e2 = sum(r[seg == k].sum() ** 2 for k in g) / P ** 2 * G / (G - 1); E, dE = (e2, G - 1) if e2 > e1 else (e1, P - 1)
    M = np.array([x.mean(1) for x in arms]); e = M - M.mean(1, keepdims=True) - M.mean(0) + M.mean(); S = M.shape[1]; pool = 2 * float((e ** 2).sum() / ((len(M) - 1) * (S - 1))); own = float(D.mean(1).var(ddof=1)); v, dv = (own, S - 1) if own > pool else (pool, (len(M) - 1) * (S - 1)); v /= S
    df = (E + v) ** 2 / (E ** 2 / dE + v ** 2 / dv); return float(D.mean()), float(T.ppf(.975, df)) * float(np.sqrt(E + v))
def words(first, letters, bare):
    """each (difference, half width): all - today, all - the same without the new letters, new bare papyrus alone - today"""
    up = lambda q: q[0] - q[1] > 0
    if not up(first): return ('NOT SHOWN THAT MORE REAL PAPYRUS HELPS',)
    o = [w for q, w in ((letters, 'IT IS THE LETTERS'), (bare, 'BARE PAPYRUS HELPS')) if up(q)]; return ('MORE REAL PAPYRUS HELPS', *(o or ['LETTERS OR BARE PAPYRUS: NOT SETTLED']))
def cmd_read(f):
    Z = np.load(f); R = Z['reader'].astype(str).tolist(); X, seg = Z['auc'], Z['seg'].astype(str); pl = Z['place'].astype(str); g = lambda a: np.array([X[R.index(f'{a}|{s}')] for s in STARTS]) if all(f'{a}|{s}' in R for s in STARTS) else None; V = {a: g(a) for a in CURVE}; V = {a: v for a, v in V.items() if v is not None}
    np.isfinite(X).all() and len(set(pl)) == len(pl) or sys.exit('REFUSED: a value is missing, or a place comes twice'); print(f'{len(pl)} fresh places on {len(set(seg))} pieces of 0814; how often a letter px beats a bare px of its window (.5 = guessing)')
    for a, v in V.items(): print(f'   {a:6s} {v.mean():.4f}   starts {np.round(v.mean(1), 4).tolist()}')
    for r in (r for r in R if r.split('|')[0] not in CURVE): print(f'   beside, no word: {r} {X[R.index(r)].mean():.4f}')
    if len(set(pl)) < 60 or len(set(seg)) < 8: print('TOO FEW PLACES FOR A WORD (60 on 8 pieces were filed)'); return None
    if not {'PUB', 'RALL'} <= set(V): print('NOT TESTED: today or all is missing at a start'); return None
    arms = list(V.values()); f = gap(V['RALL'], V['PUB'], seg, arms); no = (0., np.inf); l, b = (gap(V['RALL'], V['RBARE'], seg, arms), gap(V['RBARE'], V['PUB'], seg, arms)) if 'RBARE' in V else (no, no); w = words(f, l, b)
    for t, q, x, y in (('all minus today (letters and bare papyrus)', f, 'RALL', 'PUB'), ('all minus the same without the new letters', l, 'RALL', 'RBARE'), ('the new bare papyrus alone minus today', b, 'RBARE', 'PUB')):
        if not np.isfinite(q[1]): print(f'{t}: NOT TESTED, an arm is missing at a start'); continue
        o = {str(k): round(float((V[x] - V[y]).mean(0)[seg != k].mean()), 4) for k in sorted(set(seg))}; print(f'{t}: {q[0]:+.4f} [{q[0] - q[1]:+.4f}, {q[0] + q[1]:+.4f}]; with one piece left out {o}', 'ONE PIECE CARRIES IT' if q[0] - q[1] > 0 and min(o.values()) <= 0 else '')
    print('WORD:', ' + '.join(w), '' if len(w) > 1 else f'(a gain up to {f[0] + f[1]:+.3f} is not ruled out)')
    if 'RALLP' in V: q, k = gap(V['RALLP'], V['RALL'], seg, arms); print(f'   beside, no word: Paris 4 on top (RALLP - RALL) {q:+.4f} [{q - k:+.4f}, {q + k:+.4f}]')
    return f, l, b, w
def fake(r, gains, P, G, sp=.05, sg=.015, ss=.008, base=.65):
    """made-up AUCs: every arm x place its own quirk (sd sp), every arm x piece too (sg), every training its own luck (ss, moving all places together) and .03 a place"""
    seg = r.integers(0, G, P); seg[:G] = np.arange(G); return seg.astype(str), [base + g + r.normal(0, sp / np.sqrt(2), P) + r.normal(0, sg / np.sqrt(2), G)[seg] + r.normal(0, ss, (3, 1)) + r.normal(0, .03, (3, P)) for g in gains]
def cmd_test():
    ok = []; say = lambda t, c: (ok.append(bool(c)), print('PASS' if c else 'FAIL', t))
    print(f'made-up numbers, 3 starts; GUESSED noise: a place differs by .05 between two arms, a piece by .015, a training by .008. Letters x 2.4 = {LETTERS:.2f} doublings, bare papyrus x 3.1 = {BARE:.2f}')
    for P, G in ((60, 8), (100, 9)):
        for g, h in ((0., 0.), (.012, 0.), (.02, 0.), (.03, 0.), (0., .01), (0., .02), (.012, .01), (.02, .02)):
            r = np.random.default_rng([893980, P, int(g * 1000), int(h * 1000)]); w = []; e = (0., h * BARE, h * BARE + g * LETTERS, h * BARE + g * LETTERS)
            for _ in range(1500): seg, A = fake(r, e, P, G); w.append(words(gap(A[2], A[0], seg, A), gap(A[2], A[1], seg, A), gap(A[1], A[0], seg, A)))
            m, l, b = (np.mean([x in q for q in w]) for x in ('MORE REAL PAPYRUS HELPS', 'IT IS THE LETTERS', 'BARE PAPYRUS HELPS')); print(f'   {P} places on {G} pieces, {g:+.3f} for every doubling of letters, {h:+.3f} of bare papyrus (all minus today {e[2]:+.3f}): more helps {m:.3f}, the letters {l:.3f}, bare papyrus {b:.3f}')
            if g == h == 0: say(f'nothing helps -> any good word in at most 4 % of tries ({m:.3f})', m <= .04)
            if g == 0 and h: say(f'only bare papyrus helps -> "it is the letters" in at most 4 % ({l:.3f})', l <= .04)
            if h == 0 and g: say(f'only letters help -> "bare papyrus helps" in at most 4 % ({b:.3f})', b <= .04)
    import tempfile, os; d = tempfile.mkdtemp(dir=os.environ.get('TMPD')); r = np.random.default_rng(3); seg, A = fake(r, (0., .01, .08, .09), 80, 9); lab = np.array([f'{a}|{s}' for a in CURVE for s in STARTS]); pl = np.array([f'p{i}' for i in range(80)]); X = np.concatenate(A); np.savez(f'{d}/t.npz', auc=X, reader=lab, place=pl, seg=seg); o = cmd_read(f'{d}/t.npz'); say('a planted gain of +.08, nearly all from letters, is found and named', o and o[3] == ('MORE REAL PAPYRUS HELPS', 'IT IS THE LETTERS') and abs(o[1][0] - .07) < .03)
    np.savez(f'{d}/u.npz', auc=X[:, :40], reader=lab, place=pl[:40], seg=seg[:40]); say('40 places -> no word', cmd_read(f'{d}/u.npz') is None); k = np.array(['RBARE|512' != x for x in lab]); np.savez(f'{d}/v.npz', auc=X[k], reader=lab[k], place=pl, seg=seg); o = cmd_read(f'{d}/v.npz'); say('a lost start of RBARE: the first word stays, the other two are not tested', o and o[3] == ('MORE REAL PAPYRUS HELPS', 'LETTERS OR BARE PAPYRUS: NOT SETTLED')); print(f'{sum(ok)} of {len(ok)} PASS'); sys.exit(0 if all(ok) else 1)
if __name__ == '__main__': dict(read=cmd_read, test=cmd_test)[sys.argv[1]](*sys.argv[2:])

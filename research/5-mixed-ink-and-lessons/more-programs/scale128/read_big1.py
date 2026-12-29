"""read_big1.py (lab scale128): the test page with its amendment: does a 107 M reader get more out of REAL1's real letters than our .5 M one? Two questions, each at 97.5 %, so both together keep 95 %:
  SCROLL  0814, a scroll with hardly any letter in the training: does size carry over?      PARIS4  clear letters of half P4B, which neither net learned from: does size get more out of the same letters?
Reads one table a question (npz: auc = readers x places, reader '<ARM>|<START>', place, seg = piece); ARM = RALLP (REAL1's), RALLP_H (107 M), HALF_H (the same at half its steps, a print), others beside.
  read SCROLL.npz PARIS4.npz | chances (made-up numbers) | test"""
import sys, os, numpy as np; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scipy.stats import t as T
S = (511, 512, 513); NAMES = dict(SCROLL='THE BIGGER READER READS ANOTHER SCROLL BETTER', PARIS4='THE BIGGER READER GETS MORE OUT OF THE SAME LETTERS'); LEAST = dict(SCROLL=(30, 6), PARIS4=(60, 8))          # fewest places and pieces for a word
def gap(A, B, seg, arms, share=2):
    """read_real1.gap with 95 % shared by `share` questions: the larger error of places and of whole pieces, plus the starts' own (the larger of this pair's and the pooled one), degrees of freedom by Welch-Satterthwaite"""
    D = A - B; d = D.mean(0); P = len(d); e1 = d.var(ddof=1) / P; g = sorted(set(seg)); G = len(g); r = d - d.mean(); e2 = sum(r[seg == k].sum() ** 2 for k in g) / P ** 2 * G / (G - 1); E, dE = (e2, G - 1) if e2 > e1 else (e1, P - 1)
    M = np.array([x.mean(1) for x in arms]); e = M - M.mean(1, keepdims=True) - M.mean(0) + M.mean(); n = M.shape[1]; pool = 2 * float((e ** 2).sum() / ((len(M) - 1) * (n - 1))); own = float(D.mean(1).var(ddof=1)); v, dv = (own, n - 1) if own > pool else (pool, (len(M) - 1) * (n - 1)); v /= n
    df = (E + v) ** 2 / (E ** 2 / dE + v ** 2 / dv); return float(D.mean()), float(T.ppf(1 - .025 / share, df)) * float(np.sqrt(E + v))
def word(q, left, name):
    lo, hi = q[0] - q[1], q[0] + q[1]
    if lo > 0: return name if min(left.values()) > 0 else 'NOT SETTLED (one piece carries it)'
    if hi < 0: return 'THE BIGGER READER READS WORSE'
    return 'NO GAIN FROM SIZE ALONE, up to +.02' if hi < .02 else 'NOT SETTLED'
def one(f, key, say=print):
    Z = np.load(f); R = Z['reader'].astype(str).tolist(); X, seg, pl = Z['auc'], Z['seg'].astype(str), Z['place'].astype(str); np.isfinite(X).all() and len(set(pl)) == len(pl) or sys.exit('REFUSED: a value is missing, or a place comes twice'); V = {}
    for a in sorted({r.split('|')[0] for r in R}):
        v = [X[R.index(f'{a}|{s}')] for s in S if f'{a}|{s}' in R]; V[a] = np.array(v) if v else X[[i for i, r in enumerate(R) if r.split('|')[0] == a]]
    say(f'\n{key}: {len(pl)} places on {len(set(seg))} pieces; how often ink beats bare papyrus (.5 = guessing). SECOND LOOK: these letters were scored before with other readers'); [say(f'   {a:8s} {v.mean():.4f}   starts {np.round(v.mean(1), 4).tolist()}') for a, v in V.items()]
    if not all(a in V and len(V[a]) == 3 for a in ('RALLP', 'RALLP_H')): say('NOT TESTED: a start is missing'); return None
    if len(pl) < LEAST[key][0] or len(set(seg)) < LEAST[key][1]: say('TOO FEW PLACES FOR A WORD'); return None
    arms = [V['RALLP'], V['RALLP_H']]; q = gap(V['RALLP_H'], V['RALLP'], seg, arms); left = {str(k): round(float((V['RALLP_H'] - V['RALLP']).mean(0)[seg != k].mean()), 4) for k in sorted(set(seg))}; w = word(q, left, NAMES[key]); say(f'107 M minus .5 M: {q[0]:+.4f} [{q[0] - q[1]:+.4f}, {q[0] + q[1]:+.4f}] (97.5 %); with one piece left out {left}\nWORD: {w}')
    if 'HALF_H' in V and len(V['HALF_H']) == 3: h, k = gap(V['RALLP_H'], V['HALF_H'], seg, [V['HALF_H'], V['RALLP_H']], 1); say(f'   beside, no word: the second half of its training brought the 107 M reader {h:+.4f} [{h - k:+.4f}, {h + k:+.4f}] (its learning rate falls all the way, so part of this comes with any training)')
    return q, left, w
def cmd_read(a, b):
    r = {k: one(f, k) for k, f in (('SCROLL', a), ('PARIS4', b))}; w = [r[k][2] for k in r if r[k]]; good, bad = any(x in NAMES.values() for x in w), any('WORSE' in x for x in w); print('\nIN REAL2 THE 107 M READER ' + ('MOVES TO THE FRONT' if good and not bad else 'STAYS THE LAST ARM') + '. It says nothing about size with many more letters.'); return r
def fake(r, gain, P, G, sp, sg, ss, base=.7):
    """as read_real1.fake: every place its own quirk between two nets (sp), every piece (sg), every training its luck (ss), .03 a place and training"""
    seg = r.integers(0, G, P); seg[:G] = np.arange(G); return seg.astype(str), [base + g + r.normal(0, sp / 2 ** .5, P) + r.normal(0, sg / 2 ** .5, G)[seg] + r.normal(0, ss, (3, 1)) + r.normal(0, .03, (3, P)) for g in (0, gain)]
def cmd_chances(n=600):
    print('how often each word comes, made-up numbers, 3 starts. GUESSED noise: SCROLL 39 places on 9 pieces, a place differs by .06 between the two nets, a piece by .02, a training by .008; PARIS4 85 places on 8 segments, .05 / .015 / .008\ntrue gain | SCROLL: better, no gain | PARIS4: better, no gain | either better')
    o = {}
    for g in (0., .01, .02, .03, .04, .06, .10):
        r = np.random.default_rng([893995, int(g * 1000)]); c = np.zeros(5)
        for _ in range(n):
            w = []
            for key, a in (('SCROLL', (39, 9, .06, .02, .008)), ('PARIS4', (85, 8, .05, .015, .008))): seg, A = fake(r, g, *a); D = (A[1] - A[0]).mean(0); w.append(word(gap(A[1], A[0], seg, A), {k: D[seg != k].mean() for k in set(seg)}, NAMES[key]))
            b = [w[0] in NAMES.values(), w[1] in NAMES.values()]; c += (b[0], w[0].startswith('NO GAIN'), b[1], w[1].startswith('NO GAIN'), any(b))
        c = c / n; o[g] = c; print(f'{g:+.2f} | {c[0]:.0%}, {c[1]:.0%} | {c[2]:.0%}, {c[3]:.0%} | {c[4]:.0%}', flush=True)
    return o
def cmd_test():
    import tempfile; ok = []; say = lambda t, c: (ok.append(bool(c)), print('PASS' if c else 'FAIL', t)); import read_real1 as R1; r = np.random.default_rng(2); seg, A = fake(r, .05, 80, 9, .05, .015, .008); say('with one question alone it is read_real1.gap to the last digit', np.allclose(gap(A[1], A[0], seg, A, 1), R1.gap(A[1], A[0], seg, A), atol=1e-12) and gap(A[1], A[0], seg, A)[1] > gap(A[1], A[0], seg, A, 1)[1]); o = cmd_chances(400); say(f'no true gain: any good word in at most 5 % of tries ({o[0.][4]:.1%})', o[0.][4] <= .05); say(f'a true +.06 is found on Paris 4 in 9 of 10 tries or more ({o[.06][2]:.0%})', o[.06][2] >= .9)
    with tempfile.TemporaryDirectory(dir=os.environ.get('TMPD')) as d:
        def table(f, gain, P, G, drop=None): seg, A = fake(np.random.default_rng([4, P]), gain, P, G, .03, .005, .004); n = [f'{a}|{s}' for a in ('RALLP', 'RALLP_H', 'HALF_H') for s in S] + ['argus3|0']; X = np.concatenate([A[0], A[1], A[1] - .02, A[1][:1] + .1]); k = np.array([x != drop for x in n]); np.savez(f'{d}/{f}.npz', auc=X[k], reader=np.array(n)[k], place=np.array([f'p{i}' for i in range(P)]), seg=seg); return f'{d}/{f}.npz'
        a = cmd_read(table('a', .08, 39, 9), table('b', .08, 85, 8)); say('a planted +.08 is found and named on both', all(a[k][2] == NAMES[k] for k in a)); b = cmd_read(table('c', 0., 39, 9), table('e', -.06, 85, 8)); say('a planted loss is never called better', b['PARIS4'][2] == 'THE BIGGER READER READS WORSE' and b['SCROLL'][2] not in NAMES.values()); c = cmd_read(table('f', .08, 39, 9, 'RALLP_H|512'), table('g', .08, 40, 8)); say('a lost start or too few places: no word', c == dict(SCROLL=None, PARIS4=None))
    print(f'{sum(ok)} of {len(ok)} PASS'); sys.exit(0 if all(ok) else 1)
if __name__ == '__main__': dict(read=cmd_read, chances=cmd_chances, test=cmd_test)[sys.argv[1]](*sys.argv[2:])

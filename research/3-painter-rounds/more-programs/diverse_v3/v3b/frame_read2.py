"""lab diverse frame_read2.py: the ONE reading of frame_test.py 384457ba (imported, md5 asserted) on frame_prep.py's inputs, under (300b) as amended by the judge's answer to the 03:0x ask.
PLACEBO = the pseudo-letters (same outline on bare papyrus, with their own ring, sites, surfaces and divisor). Per side, the test is VOID unless ALL hold:
  P1 the full test run on the pseudo-letters gives word 'not shown';
  P2 their fitted amplitude at the LETTERS' winning (surface, shift) has a 95 % interval that includes 0 (one fixed fit; at a best-of-18 fit clean noise fails 22-24 % of the time, here 5-7 %: logs/void_rate.txt f8ee389e);
  P3 its size is below half the letters' amplitude (frame_test's own D1).
WORD: E3 on both sides -> re-file v3b with the shifts; E4 on both -> v3b WITHDRAWN; else NOT SHOWN, v3b stays ungraded; any void side -> VOID, same consequence as NOT SHOWN.
"""
import sys, os, json, hashlib, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); md5f = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest(); md5f(f'{H}/frame_test.py') == '384457ba2a7f04463924bbae47c7c104' or sys.exit('REFUSED: frame_test.py changed')
sys.path.insert(0, H); import frame_test as FT
def amp(p, F, j, place):
    u, g = np.unique(place, return_inverse=True); t = FT.tmpl(F, j); n, d = np.bincount(g, (t * p).sum(1), len(u)), np.bincount(g, (t * t).sum(1), len(u)); C = np.random.default_rng(59).multinomial(len(u), np.ones(len(u)) / len(u), FT.NB); return float(n.sum() / d.sum()), np.percentile((C @ n) / (C @ d), [2.5, 97.5]).tolist()
def side(Z):
    z = {k: Z[k] for k in ('p', 'E3', 'E4', 'qp', 'qE3', 'qE4', 'place')}; r = FT.test(z['p'], 0 * z['p'], z['E3'], z['E4'], z['place']); q = FT.test(z['qp'], 0 * z['qp'], z['qE3'], z['qE4'], z['place']); a, ci = amp(z['qp'], z['q' + r['win']], r['j'], z['place'])
    P = dict(P1=q['word'] == 'not shown', P2=ci[0] <= 0 <= ci[1], P3=abs(a) < r['a'] / 2); return dict(n=len(z['p']), letters=r, pseudo_own_fit=q, pseudo_amp=a, pseudo_ci=ci, placebo=P, void=not all(P.values()))
def word(A, B):
    if A['void'] or B['void']: return 'VOID (placebo): v3b stays ungraded'
    w = (A['letters']['word'], B['letters']['word']); return f"E3 ON BOTH: re-file v3b with shifts A {A['letters']['j']:+d}, B {B['letters']['j']:+d}" if w == ('E3', 'E3') else 'E4 ON BOTH: v3b WITHDRAWN' if w == ('E4', 'E4') else 'NOT SHOWN: v3b stays ungraded'
if __name__ == '__main__':
    R = {}
    for s, f in zip('AB', sys.argv[1:3]): R[s] = dict(side(np.load(f)), file=f, md5=md5f(f)); print(s, json.dumps(R[s], indent=1, default=lambda v: v.item() if hasattr(v, 'item') else str(v)))
    W = word(R['A'], R['B']); print('WORD:', W); json.dump(dict(sides=R, word=W, code=md5f(os.path.abspath(__file__))), open(sys.argv[3], 'w'), indent=1, default=lambda v: v.item() if hasattr(v, 'item') else str(v))

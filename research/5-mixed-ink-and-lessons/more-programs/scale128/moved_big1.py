"""moved_big1.py (lab scale128): a PRINT WITHOUT A WORD beside BIG1's filed read, by a script of its own, as the judge allowed (05:28 and 05:32:33). It runs only after BIG1's tables exist (HOME/SCROLL.npz), from the same stored maps with the same sources, windows and measure as score_big1.py. The only difference: 0814's public labels lie 8.79 px down and right of the ink, so they are moved 8 px up and left for every reader alike. MOVES WRITTEN DOWN BEFORE ANY SCORE: 8 px, no other. Letters of 0814: all, the faint and middle ones, the strong ones.
  print HOME LOOK OUT511 OUT512 OUT513"""
import sys, os; os.environ.setdefault('OMP_NUM_THREADS', '1'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json, numpy as np, score_real1s as N, score_big1 as S, read_big1 as RB
def main(home, lk, *outs):
    os.path.exists(f'{home}/SCROLL.npz') and os.path.exists(f'{home}/PARIS4.npz') or S.stop("BIG1's own read comes first"); [S.md5(p) == m or S.stop(f'{p} changed') for p, m in N.PINS.items()]; S.pins(); K = {k: n for k, n in json.load(open(f'{lk}/KEY.json')).items() if not n.startswith('P4_')}; W = {s: S.record(json.load(open(f'{o}/T3__RALLP_H__0B__s{s}.json')), json.load(open(S.REAL.format(s))), s) for s, o in zip(S.S, outs)}; swap = set(); V = {}; arms = ('RALLP', 'HALF_H', 'RALLP_H')
    for a in arms:
        for s in S.S: f = f'{home}/CHECK__{a}__s{s}.json'; swap |= {int(x) for x in json.load(open(f))['not_equal']} if os.path.exists(f) else set()
    for a in arms:
        for s, o in zip(S.S, outs):
            f = S.source(home, o, a, s, W[s][a], swap)
            if f: V[f'{a}__s{s}'] = f
    T = N.truths(K); print("BIG1 WITH 0814's LABELS MOVED 8 PX ONTO THE INK FOR EVERY READER. A PRINT, NO WORD. Second look.")
    for q in ('SCROLL_LIE', 'SCROLL_MOVED', 'FAINT_LIE', 'FAINT_MOVED', 'STRONG_LIE', 'STRONG_MOVED'):
        t = S.table(V, *T[q]); R = t['reader'].astype(str).tolist(); A = {a: np.array([t['auc'][R.index(f'{a}|{s}')] for s in S.S]) for a in arms if all(f'{a}|{s}' in R for s in S.S)}; print(f'\n{q}: {len(t["place"])} places on {len(set(t["seg"]))} pieces'); [print(f'   {a:8s} {v.mean():.4f}   starts {np.round(v.mean(1), 4).tolist()}') for a, v in A.items()]
        if 'RALLP' in A and 'RALLP_H' in A: h, k = RB.gap(A['RALLP_H'], A['RALLP'], t['seg'], [A['RALLP'], A['RALLP_H']], 1); print(f'   107 M minus .5 M: {h:+.4f} [{h - k:+.4f}, {h + k:+.4f}] (95 %, no word)')
        if q == 'SCROLL_LIE': z = np.load(f'{home}/SCROLL.npz'); np.array_equal(z['auc'], t['auc']) or S.stop('the unmoved table is not the filed one'); print('   = the filed table, number for number')
if __name__ == '__main__': main(*sys.argv[2:]) if sys.argv[1] == 'print' and len(sys.argv) == 7 else sys.exit(__doc__)

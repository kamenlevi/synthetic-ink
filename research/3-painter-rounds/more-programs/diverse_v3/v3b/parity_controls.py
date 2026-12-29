"""lab diverse parity_controls.py: (300) Q3's two controls, before any candidate is graded. Reads v2 dials-off (c2off) and plant3 parity views only. Prints, per side:
 (1) v2's parity reading: mean rise per offset, frame distribution, letters without a frame; the same split into s < 6 (shallow) and s >= 6;
 (2) the planted move. DECIDING STATISTIC, written before the run: CENTROID = sum_z (z - s) R(z - s) / sum R, where R is the mean painted rise over letters by offset from the parity frame over the WHOLE 17-layer column (no offset window: the rows'
     window -3..+8 would cut a shifted profile and understate the move). Pass: plant3 - v2 >= 2 layers on both sides. Beside, no word: the same centroid inside -3..+8.
     Also (the checker point 2): the frame estimate itself, plant3 vs v2, letter by letter (should move by 0).
"""
import sys, json, os, numpy as np
O = os.path.dirname(os.path.abspath(__file__)) + '/out'; W = np.arange(-3, 9); ok = []
def load(t): return [v for v in json.load(open(f'{O}/VIEWS_{t}.json'))['views'] if v['arm'] == 'D']
def cen(V, win=None):
    n = c = 0.
    for v in V:
        if v['par']['s'] is None: continue
        o = np.arange(17) - v['frames']['E3']; p = np.asarray(v['prof']); m = np.ones(17, bool) if win is None else (o >= win[0]) & (o <= win[1]); n += (o * p)[m].sum(); c += p[m].sum()
    return n / c
def prof(V): return np.nanmean([v['E3']['depth'] for v in V if v['par']['s'] is not None], 0)
for side, tag in zip('AB', sys.argv[1:3]):
    A, B = load(f'{tag}_v2c2off'), load(f'{tag}_plant3'); s = np.array([np.nan if v['par']['s'] is None else v['par']['s'] for v in A]); s2 = np.array([np.nan if v['par']['s'] is None else v['par']['s'] for v in B]); f3 = np.array([v['frames']['E3f'] for v in A]); s4 = np.array([v['s4'] for v in A])
    print(f'== {side}: {len(A)} letters, no parity frame {np.isnan(s).sum()}; near sites 1/2/3: {[sum(v["par"]["n_near"] == q for v in A) for q in (1, 2, 3)]}; least site distance {min(v["par"]["dmin"] for v in A if v["par"]["dmin"]):.1f} px')
    print('  parity s 5/25/50/75/95:', np.nanpercentile(s, [5, 25, 50, 75, 95]).round(1), '| filed E3:', np.percentile(f3, [5, 25, 50, 75, 95]), '| within 1 layer of filed E3:', round(float(np.nanmean(abs(np.rint(s) - f3) <= 1)), 3), '| within 1 of painter s4:', round(float(np.nanmean(abs(np.rint(s) - s4) <= 1)), 3))
    for nm, V in (('v2 dials-off', A), ('plant3', B)):
        print(f'  {nm:13s} rise at o -3..+8', prof(V).round(4)); [print(f'     {q}: n {len(X)}', prof(X).round(4)) for q, X in (('s < 6 ', [v for v in V if v['par']['s'] is not None and v['par']['s'] < 6]), ('s >= 6', [v for v in V if v['par']['s'] is not None and v['par']['s'] >= 6]))]
    d = cen(B) - cen(A); ok.append(d >= 2); print(f'  CENTROID v2 {cen(A):+.2f} plant3 {cen(B):+.2f} move {d:+.2f} -> {"PASS" if d >= 2 else "FAIL"} (>= 2) | beside, window -3..+8: {cen(A, (-3, 8)):+.2f} -> {cen(B, (-3, 8)):+.2f} | frame estimate plant3 - v2: max |move| {np.nanmax(abs(s2 - s)):.4f}')
print('PARITY CONTROLS', 'PASS' if len(ok) == 2 and all(ok) else 'FAIL: v3b waits')

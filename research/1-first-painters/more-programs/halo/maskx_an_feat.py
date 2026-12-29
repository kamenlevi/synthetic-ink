"""lab halo MASKX reading for ANY ONE feature (report-only, post hoc; copy of maskx_an.py 63651ddf with the feature index as an argument): the feature at real letters against the SAME measurement (outline, ring pixels, normalisation) on bare papyrus of the same window.
Per cell, places redrawn (2,000 draws, seed 7870); each letter counts once, its draws share its weight. Lines: NEAR spots, ANY spots, both.
"""
import json, sys
import numpy as np
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__))); import halo_ctrl as HC
g = lambda z: f'{z[0]:+.3f} [{z[1]:+.3f}, {z[2]:+.3f}]'
J = dict(code=HC.md5f(__import__('os').path.abspath(__file__)), cells={}); T = []
def P(*a): print(*a, flush=True); T.append(' '.join(map(str, a)))
FI = int(sys.argv[2]); J['feature'] = HC.NAMES[FI]
for pair in sys.argv[3:]:
    h, x = pair.split(':'); Z = dict(np.load(h)); X = dict(np.load(x)); assert (Z['item'] == X['item']).all(); c = str(Z['cell']); hR, hB = Z['REAL'][:, FI], Z['BLANK'][:, FI]
    assert np.allclose(X['real_check'], Z['REAL'][:, 4], equal_nan=True); J['cells'][c] = C = {}
    P(f'=== {c} {HC.NAMES[FI]}: {len(hR)} letters; npz {HC.md5f(h)}, maskx {HC.md5f(x)}')
    for nm, arr in (('NEAR', X['near'][:, :, FI]), ('ANY', X['any'][:, :, FI]), ('BOTH', np.concatenate([X['near'][:, :, FI], X['any'][:, :, FI]], 1))):
        ok = ~np.isnan(hR) & ~np.isnan(hB) & (~np.isnan(arr)).any(1)
        if ok.sum() < 10: P(f'  {nm}: {ok.sum()} letters, too few'); C[nm] = dict(n=int(ok.sum())); continue
        W = HC.draws(Z['place'][ok], 2000, 7870 if FI == 4 else 7870 + FI); _, vR = HC.wstats(hR[ok][:, None], W); _, vB = HC.wstats(hB[ok][:, None], W); mX, vX = HC.wstats(arr[ok], W)
        C[nm] = o = dict(n=int(ok.sum()), places=int(len(np.unique(Z['place'][ok]))), draws=int((~np.isnan(arr[ok])).sum()), sd_REAL=HC.ci(np.sqrt(vR)), sd_X=HC.ci(np.sqrt(vX)), sd_BLANK=HC.ci(np.sqrt(vB)), excess_REAL=HC.ci(HC.ssq(vR - vB)), excess_X=HC.ci(HC.ssq(vX - vB)), delta=HC.ci(vR - vX), s_ink=HC.ci(HC.ssq(vR - vX)), f=HC.ci((vX - vB) / (vR - vB)))
        P(f'  {nm}: n {o["n"]} letters on {o["places"]} places ({o["draws"]} spots, {int((sel := (~ok & ~np.isnan(hR))).sum())} letters without one) | sd REAL {o["sd_REAL"][0]:.3f}, EXACT-MASK {o["sd_X"][0]:.3f}, BLANK {o["sd_BLANK"][0]:.3f} | spread beyond BLANK: REAL {g(o["excess_REAL"])}, EXACT-MASK {g(o["excess_X"])} | Delta {g(o["delta"])}, s_ink {g(o["s_ink"])}, f {g(o["f"])}')
json.dump(J, open(sys.argv[1], 'w'), indent=1); open(sys.argv[1][:-5] + '.txt', 'w').write('\n'.join(T) + '\n')

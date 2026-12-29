"""lab halo report-only, post hoc: all 8 fit_paintv features, real letter vs BARE PAPYRUS OF ITS OWN WINDOW through the IDENTICAL pixels (MASKX BOTH spots), next to
fit_paintv's own comparison (real vs the painter's host, REAL through al, BLANK through bl). Per cell, places redrawn (2,000 draws, seed 7900 + feature), each letter once.
Columns: mean REAL - mean OWN-WINDOW BARE (the ink effect through identical pixels) | mean REAL - mean BLANK (fit_paintv's effect) | var REAL - var OWN-WINDOW BARE.
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import halo_ctrl as HC
g = lambda z: f'{z[0]:+.3f} [{z[1]:+.3f}, {z[2]:+.3f}]'; J = dict(code=HC.md5f(os.path.abspath(__file__)), cells={}); T = []
def P(*x): print(*x, flush=True); T.append(' '.join(map(str, x)))
for pair in sys.argv[2:]:
    h, x = pair.split(':'); Z = dict(np.load(h)); X = dict(np.load(x)); assert (Z['item'] == X['item']).all(); c = str(Z['cell']); J['cells'][c] = C = {}
    P(f'=== {c}: real letter vs bare papyrus of its own window through the identical pixels (MASKX BOTH) | fit_paintv: real vs host | places redrawn')
    for fi, nm in enumerate(HC.NAMES):
        r, b = Z['REAL'][:, fi], Z['BLANK'][:, fi]; arr = np.concatenate([X['near'][:, :, fi], X['any'][:, :, fi]], 1); ok = ~np.isnan(r) & ~np.isnan(b) & (~np.isnan(arr)).any(1)
        W = HC.draws(Z['place'][ok], 2000, 7900 + fi); mR, vR = HC.wstats(r[ok][:, None], W); mB, vB = HC.wstats(b[ok][:, None], W); mX, vX = HC.wstats(arr[ok], W)
        o = C[nm] = dict(n=int(ok.sum()), ink_mean=HC.ci(mR - mX), fit_paintv_mean=HC.ci(mR - mB), bare_vs_host_mean=HC.ci(mX - mB), ink_var=HC.ci(vR - vX), sd_REAL=float(np.sqrt(vR[0])), sd_BARE=float(np.sqrt(vX[0])), sd_HOST=float(np.sqrt(vB[0])))
        P(f'  {nm:16s} n {o["n"]:3d} | mean: REAL - own bare {g(o["ink_mean"])}, REAL - host (fit_paintv) {g(o["fit_paintv_mean"])}, own bare - host {g(o["bare_vs_host_mean"])} | var REAL - var own bare {g(o["ink_var"])} | sd REAL {o["sd_REAL"]:.3f}, own bare {o["sd_BARE"]:.3f}, host {o["sd_HOST"]:.3f}')
json.dump(J, open(sys.argv[1], 'w'), indent=1); open(sys.argv[1][:-5] + '.txt', 'w').write('\n'.join(T) + '\n')

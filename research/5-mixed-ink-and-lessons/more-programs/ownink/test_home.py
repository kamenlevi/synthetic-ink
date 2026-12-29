"""home(p) against the crop's own collar on 0139: must say nearly the same grey and grain"""
import json, numpy as np, maker as M, own as O
S = M.Side(json.load(open(f'{O.H}/sides.json'))['learn'], 38, 1); R = [M.home(p) for p in S.P]; print(sum(r is None for r in R), 'of', len(R), 'without'); w = S.P[0].w; d = O.edt(w.lab != S.P[0].k); m = w.bare & (d > 4) & (d <= 28); print('px in 28:', m.sum()); a, g = R[0]; print('grey, off by', np.abs(a - O.prof(np.asarray(w.v), m)).mean().round(2), 'grain', g.round(2))
q = [M.make(S, 'like', i, 1) for i in range(3)]; print('OK', [x['rec'][0] for x in q])

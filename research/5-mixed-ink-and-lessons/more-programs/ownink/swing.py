"""swing.py SIDE SEED N WAY..: is made ink flatter than real ink? middle over crops of the grey's swing (blocks of 4 px, 17 layers) over the stroke with 12 px round it, made ink against the bank's strokes moved whole; and for the twins"""
import sys, json, numpy as np, maker as M, own as O
side, seed, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); S = M.Side(json.load(open(f'{O.H}/sides.json'))[side], 38, seed)
for w in sys.argv[4:]:
    R = []
    for i in range(n):
        q = M.make(S, w, i, seed); m = O.quarter((O.edt(~q['K']) <= 12)).mean((1, 3)) > .5; R.append([[O.quarter(q[k].astype(np.float32)).mean((2, 4))[z][:, m].std(1).mean() for z in (slice(0, 5), slice(5, 11), slice(11, 17))] for k in ('ink', 'twin')])
    print(w, 'swing of stroke, twin; layers 0-4, 5-10, 11-16:', np.median(R, 0).round(1).tolist(), flush=True)

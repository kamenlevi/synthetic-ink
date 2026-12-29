""""""
import os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, kit3 as K
if __name__ == '__main__':
    d, fs = sys.argv[1], sys.argv[2:]; bad = 0; print('kit', K.md5(f'{H}/kit3.py'))
    for part in ('TUNE', 'DEV'):
        T = K.load(d, part)
        for nm, st, now in (('real', 'REAL', K.many(d, T['J'], 'REAL', procs=8)), ('bare', 'BLANK', K.many(d, T['J'], 'BLANK', procs=8)), ('painter v2', 'BASE', K.many(d, T['J'], 'BASE', procs=8)), ('v2, fixes OFF', 'BASE', K.many(d, T['J'], 'FIX', fs, [K.mod(f).OFF for f in fs], 8))):
            w = [(float(np.nanmax(np.abs(np.asarray(a[k], float) - np.asarray(b[k], float)), initial=0)), bool((np.isnan(np.asarray(a[k], float)) == np.isnan(np.asarray(b[k], float))).all())) for a, b in zip(T[st], now) for k in a if np.size(a[k])]; m = max(x[0] for x in w); n = all(x[1] for x in w); bad += m > 1e-5 or not n; print(f"{part} {nm}: {len(now)} letters, {len(T[st][0])} lines, largest difference {m:.2e}, same gaps {n}")
    print('ALL THE SAME' if not bad else 'DIFFERENT: rebuild first'); sys.exit(bad > 0)

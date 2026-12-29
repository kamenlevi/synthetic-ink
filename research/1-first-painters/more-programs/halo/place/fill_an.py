"""lab place amendment 1: the FILL ALONE line (the test rules per cell and proxy reader, beside LETTER PLACE. Places redrawn, 2,000 draws, seed 7914 (LETTER PLACE re-printed with the same draws).
"""
import json, os, sys
import numpy as np
sys.path.insert(0, 'LABS/LAB_HALO_0211/code'); import halo_ctrl as HC
g = lambda z: f'{z[0]:+.3f} [{z[1]:+.3f}, {z[2]:+.3f}]'; J = dict(code=HC.md5f(os.path.abspath(__file__)), cells={}); T = []
for f in sys.argv[2:]:
    Z = dict(np.load(f)); c = str(Z['cell']); ok = ~np.isnan(Z['FILL'][:, 0]); W = HC.draws(Z['letter_place'].astype(str)[ok], 2000, 7914); C = J['cells'][c] = dict(npz=HC.md5f(f), n=int(ok.sum()))
    T.append(f'=== {c}: {ok.sum()} letters, {len(np.unique(Z["letter_place"][ok]))} places')
    for k, r in enumerate(Z['WIN_RD']):
        fl = HC.ci(HC.wstats(Z['FILL'][ok][:, [k]], W)[0]); lp = HC.ci(HC.wstats(Z['LP'][ok][:, [k]], W)[0]); C[str(r)] = dict(fill_alone=fl, letter_place=lp)
        T.append(f'  {r:8s} FILL ALONE {g(fl)} | LETTER PLACE {g(lp)}')
json.dump(J, open(sys.argv[1], 'w'), indent=1); open(sys.argv[1][:-5] + '.txt', 'w').write('\n'.join(T) + '\n'); print('\n'.join(T))

"""lab place follow-up INKGOOD analysis (place/PREREG_INKGOOD.md): INK FLOOR, LETTER PLACE (bar alone and with the 1/4 rule, as place_an.py) and FILL ALONE for G0 and M0.
"""
import json, os, sys
import numpy as np
sys.path.insert(0, 'LABS/LAB_HALO_0211/code'); import halo_ctrl as HC
g = lambda z: f'{z[0]:+.3f} [{z[1]:+.3f}, {z[2]:+.3f}]'; J = dict(code=HC.md5f(os.path.abspath(__file__)), cells={}); T = []
for f in sys.argv[2:]:
    Z = dict(np.load(f)); c = str(Z['cell']); ok = ~np.isnan(Z['IF'][:, 0]); W = HC.draws(Z['letter_place'].astype(str)[ok], 2000, 7941); C = J['cells'][c] = dict(npz=HC.md5f(f), n=int(ok.sum()))
    T.append(f'=== {c}: {ok.sum()} letters, {len(np.unique(Z["letter_place"][ok]))} places')
    for k, r in enumerate(Z['WIN_RD']):
        l_, i_, f_ = (HC.wstats(Z[x][ok][:, [k]], W)[0] for x in ('LP', 'IF', 'FILL')); L, I_, F = HC.ci(l_), HC.ci(i_), HC.ci(f_)
        ink = float(np.mean(i_[1:] - (I_[0] - I_[1]) > 0)); bar = float(np.mean(l_[1:] + (L[2] - L[0]) < .02)); joint = float(np.mean((l_[1:] + (L[2] - L[0]) < .02) & (l_[1:] < i_[1:] / 4)))
        C[str(r)] = dict(ink_floor=I_, ink_floor_rate=ink, letter_place=L, letter_place_rate_bar=bar, letter_place_rate_joint=joint, fill_alone=F)
        T.append(f'  {r:3s} INK FLOOR {g(I_)} confirmed in {100 * ink:.1f}% | LETTER PLACE {g(L)} bar alone {100 * bar:.1f}%, with 1/4 rule {100 * joint:.1f}% | FILL ALONE {g(F)}')
json.dump(J, open(sys.argv[1], 'w'), indent=1); open(sys.argv[1][:-5] + '.txt', 'w').write('\n'.join(T) + '\n'); print('\n'.join(T))

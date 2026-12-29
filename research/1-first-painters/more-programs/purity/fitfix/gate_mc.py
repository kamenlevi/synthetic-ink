"""REPORT-ONLY Monte Carlo precision check of (84)'s gate quantity G on <cell>-0814 under the same mask (REF = HOST), added after the
pre-registered run showed a lower end of exactly 0 with 2.6 % of draws <= 0 in 1B. The pre-registered word stays the 2000-draw seed-7840 one.
"""
import sys, numpy as np
sys.path.insert(0, 'LABS/LAB_PURITY_0211/fitfix/code'); import analyse as A
Z = dict(np.load(sys.argv[1], allow_pickle=False)); c = str(Z['cell']); m = 'same'; ix = Z[f'{m}|ix']
sc, place = Z['scroll'].astype(str), Z['place'].astype(str); sel = sc[ix] == 'PHerc0814'
R, T, H = (Z[f'{m}|{s}'][sel, 4] for s in ('REAL', 'TODAY', 'BLANK')); val = ~np.isnan(R) & ~np.isnan(T) & ~np.isnan(H)
def share(seed, nb):
    W = A.draws(place[ix][sel], nb, seed) * val; vx, vt, vh = (A.mv(W, x)[1] for x in (R, T, H)); G = np.maximum(vx - vh, 0) - np.maximum(vt - vh, 0)
    gb = G[1:]; return float(G[0]), float((gb <= 0).mean()), float(np.percentile(gb, 2.5))
print(f'{c} 0814 same: n {int(val.sum())} letters, {len(np.unique(place[ix][sel]))} places')
for s in (7840, 7841, 7842, 7843, 7844, 7845): pt, sh, lo = share(s, 2000); print(f'  seed {s} 2000 draws: G {pt:+.4f}  share <= 0 {sh:.2%}  2.5 % end {lo:+.4f}')
pt, sh, lo = share(7850, 20000); print(f'  seed 7850 20000 draws: share <= 0 {sh:.2%} (binomial MC SD {np.sqrt(sh * (1 - sh) / 20000):.2%})  2.5 % end {lo:+.4f}')

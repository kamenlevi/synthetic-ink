"""counts only, inside one side-A build: why does donor_only not find some donors? ink.I[:, 9] = px of the donor component in its tile"""
import sys, os; H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, H); a = sys.argv; sys.argv = a[:1]; import dv_measure as DM; sys.argv = a; import numpy as np; from scipy import ndimage as ndi
P = DM.Painter('A', f'{H}/dials/DIALS_A_v4ro1.json'); I = np.asarray(P.ink.I); lab = P.ink.lab; c = dict(n=0, total_smaller_than_own=0, ambiguous=0, touches_255=0, tile_edge=0, best_8conn_match=0, two_piece_sum_match=0); rel = []; oth = np.zeros(256, int)
for i in range(len(I)):
    t = np.asarray(lab[i]); K = t == 1; n = int(I[i, 9]); s = int(K.sum())
    if s == n: continue
    l, _ = ndi.label(K); z = np.bincount(l.ravel())[1:]
    if (z == n).sum() == 1: continue
    c['n'] += 1; c['total_smaller_than_own'] += s < n; c['ambiguous'] += (z == n).sum() > 1; c['touches_255'] += bool((ndi.binary_dilation(K) & (t == 255)).any()); c['tile_edge'] += bool(K[[0, -1]].any() or K[:, [0, -1]].any()); z8 = np.bincount(ndi.label(K, np.ones((3, 3)))[0].ravel())[1:]; c['best_8conn_match'] += (z8 == n).any(); c['two_piece_sum_match'] += any(z[p] + z[q] == n for p in range(min(len(z), 12)) for q in range(p)); rel.append(z.max() / n)
print(c, 'largest piece / own px, quantiles 5 25 50 75 95:', np.round(np.quantile(rel, [.05, .25, .5, .75, .95]), 3).tolist(), 'label values', {int(v): int(k) for v, k in zip(*np.unique(np.asarray(lab[:200]), return_counts=True))}, flush=True)

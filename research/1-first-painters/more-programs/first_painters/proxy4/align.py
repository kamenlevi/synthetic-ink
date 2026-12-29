""""""
import sys, json; import numpy as np; from scipy import ndimage as ndi; R = {}
for f in (0, 1):
    z = np.load(f'{sys.argv[1]}/VENUE_{f}.npz'); o = []
    for i in range(int(z['n'])):
        M = np.unpackbits(z[f'M{i}'], axis=-1).astype(bool); K = (z[f'T{i}'] >= 128) & M; D = np.zeros((160, 160)); D[M] = np.abs(z[f'ink{i}'].astype(float) - z[f'zero{i}']).mean(0); c = lambda w: np.array(ndi.center_of_mass(w)); dc = c(D) - c(K.astype(float)); best = max(((np.corrcoef(D[M], np.roll(K, (a, b), (0, 1))[M])[0, 1], a, b) for a in range(-12, 13, 2) for b in range(-12, 13, 2))); o.append((np.hypot(*dc), D[K].mean() / D[M & ~K].mean(), np.hypot(best[1], best[2]), dc[0], dc[1]))
    o = np.array(o); q = lambda j: [round(float(v), 2) for v in np.percentile(o[:, j], [10, 50, 90])]; R[f] = dict(letters=len(o), centroid_px_10_50_90=q(0), inside_over_ring_10_50_90=q(1), best_shift_px_10_50_90=q(2), mean_offset_yx=[round(float(v), 2) for v in o[:, 3:5].mean(0)], share_best_shift_over_6px=round(float((o[:, 2] > 6).mean()), 2)); print('model', f, R[f])
json.dump(R, open(sys.argv[2], 'w'), indent=1)

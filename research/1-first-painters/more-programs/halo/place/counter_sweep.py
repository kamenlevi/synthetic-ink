"""lab place COUNTER POST HOC sweep (not pre-registered; prediction in chain.log before running): XH (swap4's halo rule on a k-crop cover) at several cover densities.
Same 1,500 real 0814 outlines as counter_sim.py (seed 7961); spots from seed 7962. One greedy cover a spot; XH is read at snapshots when the uncovered share first drops below each target.
"""
import argparse, json, os, sys, time
import cv2, numpy as np
from scipy.signal import fftconvolve
sys.path.insert(0, 'LABS/LAB_HALO_0211/code'); import halo_ctrl as HC
sys.path.insert(0, 'LABS/LAB_HALO_0211/place/code'); from counter_sim import S, auc, far, put
TARGETS = (.60, .45, .30, .20, .10, .03)
def main(a):
    sys.path[:0] = [HC.FN, HC.F4]; import a3data as A, items3
    A.frozen(); P = items3.cg5.Pack(a.pack, 1, 'train'); I = np.load(f'{a.ink}/ink_1B/ITEMS3_1B.npz')['items']; rng = np.random.default_rng(7961); t0 = time.time()
    sel = [i for i in range(len(I)) if str(P.w[int(I[i][6])]['sample']) == 'PHerc0814']; sel = list(rng.permutation(sel)[:1500]); L = []
    for i in sel:
        K = items3.outline(P, I[i])[0]; ys, xs = np.nonzero(K)
        if len(ys) < 60: continue
        L.append(K[ys.min():ys.max() + 1, xs.min():xs.max() + 1].copy())
    halo = lambda m: cv2.dilate(m.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0; rng = np.random.default_rng(7962); R = {}
    def xh(placed, k):
        crops = [np.any([placed[j] for j in range(i, len(placed), k)], 0) if len(placed) > i else np.zeros((S, S), bool) for i in range(k)]; c = np.sum(crops, 0); one = c == 1
        H = np.stack([halo(x) for x in crops]); own = np.argmax(np.stack(crops), 0); H[own, np.arange(S)[:, None], np.arange(S)[None, :]] = False; lab = one & ~H.any(0)
        items = [placed[j] for j in range(0, len(placed), max(1, len(placed) // 6))][:6]; f = np.where(lab, 0., 1.)
        return [auc(f, K, far(K)) - .5 for K in items], float(lab.mean()), float(np.mean([x.mean() for x in crops])), float((c == 0).mean()), len(placed)
    for s in range(a.spots):
        unc = np.ones((S, S), bool); placed = []; ti = 0
        for _ in range(200):
            m = L[rng.integers(len(L))]; sc = fftconvolve(unc.astype(float), m[::-1, ::-1].astype(float), 'valid'); y, x = np.unravel_index(np.argmax(sc), sc.shape)
            if sc[y, x] < .5 * m.sum(): continue
            M = put(m, y, x); placed.append(M); unc &= ~M
            while ti < len(TARGETS) and unc.mean() < TARGETS[ti]:
                for k in (4, 6):
                    if len(placed) >= k: v, lb, ink, gap, n = xh(placed, k); d = R.setdefault(f'{TARGETS[ti]:.2f} k{k}', dict(AW=[], lab=[], ink=[], gap=[], n=[])); d['AW'] += v; d['lab'].append(lb); d['ink'].append(ink); d['gap'].append(gap); d['n'].append(n)
                ti += 1
            if ti == len(TARGETS): break
    O = dict(code=HC.md5f(os.path.abspath(__file__)), letters=len(L), spots=a.spots, seed_spots=7962, rows={})
    for key in sorted(R, key=lambda z: (z.split()[1], -float(z.split()[0]))):
        d = R[key]; x = np.array(d['AW']); se = x.std() / np.sqrt(len(x)); O['rows'][key] = dict(AW=float(x.mean()), ci=[float(x.mean() - 1.96 * se), float(x.mean() + 1.96 * se)], n=len(x), labelled=float(np.mean(d['lab'])), ink_share=float(np.mean(d['ink'])), gap=float(np.mean(d['gap'])), letters=float(np.mean(d['n'])))
        r = O['rows'][key]; print(f'stop below {key.split()[0]} uncovered, {key.split()[1]}: XH AW {r["AW"]:+.3f} [{r["ci"][0]:+.3f}, {r["ci"][1]:+.3f}] n {r["n"]} | labelled {100 * r["labelled"]:.1f}% | gap {100 * r["gap"]:.1f}% | ink a crop {100 * r["ink_share"]:.1f}% | letters a spot {r["letters"]:.1f}', flush=True)
    print(f'{time.time() - t0:.0f} s'); json.dump(O, open(a.out, 'w'), indent=1)
if __name__ == '__main__':
    p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'ink', 'out')]; p.add_argument('--spots', type=int, default=150); main(p.parse_args())

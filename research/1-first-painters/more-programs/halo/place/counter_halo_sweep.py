"""lab place COUNTER POST HOC: the XH ("SOLO-H") sweep at several exclusion widths r, after the skeptic showed swap4 excludes the other letter's mask M (median reach about 32 px beyond K), not 4 px,
and the painter lab's usual labels leave 8 px around the painted field. Prediction in chain.log before running. Same letters (seed 7961) and spots (seed 7962) as counter_sweep.py, so the r = 4 (square) rows must
reproduce COUNTER_SWEEP.json exactly (asserted). A px is labelled (in all k crops) only if it is ink in exactly one crop and farther than r from every other crop's ink; r = 4 uses the 9 x 9 square as before,
"""
import argparse, json, os, sys, time
import cv2, numpy as np
from scipy.signal import fftconvolve
sys.path.insert(0, 'LABS/LAB_HALO_0211/code'); import halo_ctrl as HC
sys.path.insert(0, 'LABS/LAB_HALO_0211/place/code'); from counter_sim import S, auc, far, put
from counter_sweep import TARGETS
from scipy.ndimage import distance_transform_edt as EDT
NCHK = [0]
def auc_bin(f, K, F):
    """AUC of a 0/1 score, K vs F, by counting; checked against the rank AUC on the first 40 calls"""
    nk, nf, a, b = K.sum(), F.sum(), f[K].sum(), f[F].sum(); v = float((a * (nf - b) + .5 * (a * b + (nk - a) * (nf - b))) / (nk * nf))
    if NCHK[0] < 40: NCHK[0] += 1; assert abs(v - auc(f, K, F)) < 1e-12, 'counting AUC differs from rank AUC'
    return v
KER0 = {'4sq': np.ones((9, 9), np.uint8), '8': cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)), '20': cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41)), '32': cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (65, 65))}; KER = dict(KER0)
def main(a):
    global TARGETS, KER
    if a.lean: TARGETS = (.45, .30, .20, .10); KER = {r: KER0[r] for r in ('4sq', '8', '32')}
    assert a.lean or a.seed == 7962, 'the replication check needs seed 7962'          # LEAN: k 4 only, stops 45-10 %, the cover stops at the 10 % crossing (so spots differ from COUNTER_SWEEP: no replication)
    sys.path[:0] = [HC.FN, HC.F4]; import a3data as A, items3
    A.frozen(); P = items3.cg5.Pack(a.pack, 1, 'train'); I = np.load(f'{a.ink}/ink_1B/ITEMS3_1B.npz')['items']; rng = np.random.default_rng(7961); t0 = time.time()
    sel = [i for i in range(len(I)) if str(P.w[int(I[i][6])]['sample']) == 'PHerc0814']; sel = list(rng.permutation(sel)[:1500]); L = []
    for i in sel:
        K = items3.outline(P, I[i])[0]; ys, xs = np.nonzero(K)
        if len(ys) < 60: continue
        L.append(K[ys.min():ys.max() + 1, xs.min():xs.max() + 1].copy())
    rng = np.random.default_rng(a.seed); R = {}
    def xh(placed, k):
        crops = [np.any([placed[j] for j in range(i, len(placed), k)], 0) if len(placed) > i else np.zeros((S, S), bool) for i in range(k)]; c = np.sum(crops, 0); one = c == 1
        own = np.argmax(np.stack(crops), 0); items = [placed[j] for j in range(0, len(placed), max(1, len(placed) // 6))][:6]; out = {}
        D = [EDT(~x) for x in crops]                                                   # exact Euclidean distance to each crop's ink (0 on ink): a disk of radius r = D <= r
        for r, ker in KER.items():
            H = np.stack([cv2.dilate(x.astype(np.uint8), ker) > 0 for x in crops]) if r == '4sq' else np.stack([d <= int(r) for d in D]); H[own, np.arange(S)[:, None], np.arange(S)[None, :]] = False; lab = one & ~H.any(0); f = np.where(lab, 0., 1.)
            out[r] = ([auc_bin(f, K, far(K)) - .5 for K in items], float(lab.mean()))
        return out, float((c == 0).mean())
    for s in range(a.spots):
        unc = np.ones((S, S), bool); placed = []; ti = 0
        for _ in range(200):
            m = L[rng.integers(len(L))]; sc = fftconvolve(unc.astype(float), m[::-1, ::-1].astype(float), 'valid'); y, x = np.unravel_index(np.argmax(sc), sc.shape)
            if sc[y, x] < .5 * m.sum(): continue
            M = put(m, y, x); placed.append(M); unc &= ~M
            while ti < len(TARGETS) and unc.mean() < TARGETS[ti]:
                for k in ((4,) if a.lean else (4, 6)):
                    if len(placed) >= k:
                        out, gap = xh(placed, k)
                        for r, (v, lb) in out.items(): d = R.setdefault((r, k, TARGETS[ti]), dict(AW=[], lab=[], gap=[])); d['AW'] += v; d['lab'].append(lb); d['gap'].append(gap)
                ti += 1
            if ti == len(TARGETS): break
    O = dict(code=HC.md5f(os.path.abspath(__file__)), letters=len(L), spots=a.spots, seed_spots=a.seed, lean=a.lean, rows={}); ref = json.load(open('LABS/LAB_HALO_0211/place/COUNTER_SWEEP.json'))['rows']
    for (r, k, t) in sorted(R, key=lambda z: (list(KER).index(z[0]), z[1], -z[2])):
        d = R[(r, k, t)]; x = np.array(d['AW']); se = x.std() / np.sqrt(len(x)); key = f'r{r} k{k} {t:.2f}'
        O['rows'][key] = dict(AW=float(x.mean()), ci=[float(x.mean() - 1.96 * se), float(x.mean() + 1.96 * se)], n=len(x), labelled=float(np.mean(d['lab'])), gap=float(np.mean(d['gap'])))
        if r == '4sq' and not a.lean: q = ref[f'{t:.2f} k{k}']; assert abs(q['AW'] - O['rows'][key]['AW']) < 1e-12 and q['n'] == len(x), ('r4 does not reproduce COUNTER_SWEEP', key)
        q = O['rows'][key]; print(f'exclusion {r:>3s} px, k{k}, stop below {t:.2f} uncovered: AW {q["AW"]:+.3f} [{q["ci"][0]:+.3f}, {q["ci"][1]:+.3f}] n {q["n"]} | labelled {100 * q["labelled"]:.1f}% | gap {100 * q["gap"]:.1f}%', flush=True)
    print(('LEAN run (no replication check)' if a.lean else 'r = 4 rows reproduce COUNTER_SWEEP.json exactly') + f'; {time.time() - t0:.0f} s'); json.dump(O, open(a.out, 'w'), indent=1)
if __name__ == '__main__':
    p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'ink', 'out')]; p.add_argument('--spots', type=int, default=150); p.add_argument('--lean', action='store_true'); p.add_argument('--seed', type=int, default=7962); main(p.parse_args())

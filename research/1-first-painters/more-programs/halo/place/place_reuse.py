"""lab place diagnosis (report-only, post hoc, no reader): how much do the painted training items REUSE their host spots, per cell and scroll? the painter lab's note: '0814 has about 21
training places, 0139 about 44. Few places may be the reason [for 0814's memory +.236 vs 0139's +.035]; untested.' This prints the item-level facts a memory would feed on:
  items, letters (comp), host windows, host places (the host window's place), host spots (host, hy0, hx0), items per spot;
  per labelled host pixel: how many items labelled it, and the share of the items covering it that labelled it (the census's pixel memory; mean over labelled px);
  the perfect pixel memory's crop AUC (K against > 8 px from K), all items, unpainted (as CENSUS_SWAP4's 'L' line, which prints .875 for 1B 0814 and .898 for 0B 0139).
"""
import argparse, json, os, sys, time
import cv2, numpy as np
from scipy.stats import rankdata
sys.path.insert(0, 'LABS/LAB_HALO_0211/code'); import halo_ctrl as HC
def auc(s, pos, neg):
    a, b = s[pos], s[neg]; r = rankdata(np.concatenate([a, b])); return float((r[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b)))
def main(a):
    sys.path[:0] = [HC.FN, HC.F4]; import a3data as A, items3
    cg5, px, a2, run = A.frozen(); O = dict(code=HC.md5f(os.path.abspath(__file__)), cells={}); t0 = time.time()
    for c in a.cells:
        f = int(c[0]); d = f'{a.ink}/ink_{c}'; J = json.load(open(f'{d}/INK.json')); assert not J['dry'] and J['split_md5'] == A.md5f(a.split)
        D = A.Data(a.pack, f); P = items3.cg5.Pack(a.pack, f, 'train'); I = np.load(f'{d}/ITEMS3_{c}.npz')['items']
        sc = np.array([str(P.w[int(r[6])]['sample']) for r in I]); same = float(np.mean([str(P.w[int(r[3])]['sample']) == str(P.w[int(r[6])]['sample']) for r in I])); hw = np.array([P.names[int(r[6])] for r in I]); hp = np.array([str(D.seg[h]) for h in hw]); C = O['cells'][c] = {}   # grouped by the HOST's scroll (memory forms at hosts)
        for s in sorted(set(sc)):
            ii = np.flatnonzero(sc == s); spots = [(hw[i], int(I[i][7]), int(I[i][8])) for i in ii]; us, cnt = np.unique(np.array([f'{a_}|{b_}|{c_}' for a_, b_, c_ in spots]), return_counts=True)
            fK, fC, aucs, auco = {}, {}, [], []
            for i in ii:
                h = hw[i]; y, x = int(I[i][7]), int(I[i][8]); K = items3.outline(P, I[i])[0]; T = D.T(h)
                if h not in fK: fK[h] = np.zeros(T.shape, np.float32); fC[h] = np.zeros(T.shape, np.float32)
                fK[h][y:y + 160, x:x + 160] += K; fC[h][y:y + 160, x:x + 160] += 1
            lab_n, lab_share = [], []
            for h in fK:
                m = fK[h] > 0; lab_n.append(fK[h][m]); lab_share.append((fK[h] / np.maximum(fC[h], 1))[m])
            lab_n, lab_share = np.concatenate(lab_n), np.concatenate(lab_share)
            for i in ii[np.random.default_rng(7920).permutation(len(ii))[:600]]:
                h = hw[i]; y, x = int(I[i][7]), int(I[i][8]); K = items3.outline(P, I[i])[0]; sd = cv2.distanceTransform((~K).astype(np.uint8), cv2.DIST_L2, 5)
                aucs.append(auc((fK[h] / np.maximum(fC[h], 1))[y:y + 160, x:x + 160], K, sd > 8)); k_, c_ = fK[h][y:y + 160, x:x + 160] - K, fC[h][y:y + 160, x:x + 160] - 1
                auco.append(auc(k_ / np.maximum(c_, 1), K, sd > 8))   # leave-one-out: only the OTHER items at overlapping spots
            C[s] = dict(items=int(len(ii)), letters=int(len(set(I[ii, 2]))), host_windows=int(len(set(hw[ii]))), host_places=int(len(set(hp[ii]))), host_spots=int(len(us)),
                        items_per_spot=dict(mean=float(cnt.mean()), median=float(np.median(cnt)), max=int(cnt.max())), labelled_px_times_labelled=dict(mean=float(lab_n.mean()), median=float(np.median(lab_n))),
                        labelled_px_share_of_covering_items=dict(mean=float(lab_share.mean()), median=float(np.median(lab_share))), perfect_memory_crop_auc=dict(mean=float(np.mean(aucs)), n=len(aucs)), leave_one_out_memory_crop_auc=dict(mean=float(np.mean(auco)), n=len(auco)), source_scroll_equals_host_scroll=same)
            q = C[s]; print(f'{c} {s}: {q["items"]} items, {q["letters"]} letters, {q["host_windows"]} host windows, {q["host_places"]} host places, {q["host_spots"]} host spots '
                            f'({q["items_per_spot"]["mean"]:.1f} items a spot, max {q["items_per_spot"]["max"]}); a labelled host px is labelled by {q["labelled_px_times_labelled"]["mean"]:.1f} items '
                            f'(share of covering items {q["labelled_px_share_of_covering_items"]["mean"]:.2f}); perfect pixel memory crop AUC {q["perfect_memory_crop_auc"]["mean"]:.3f}, leave-one-out {q["leave_one_out_memory_crop_auc"]["mean"]:.3f} ({len(aucs)} crops); {time.time() - t0:.0f} s', flush=True)
        del D, P
    json.dump(O, open(a.out, 'w'), indent=1)
if __name__ == '__main__':
    p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'ink', 'out')]; p.add_argument('cells', nargs='+'); main(p.parse_args())

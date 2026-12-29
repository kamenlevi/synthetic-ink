"""lab place: MATCH re-read under the test rules (MEMORY two-sided: the range within +-.05 of chance), report-only. Same computation as place_match.py c6be01a6; adds the two-sided pass rate. MEMORY with own and held-out spots compared only within context strata.
c1 = share of labelled px (T >= 64) in the host crop widened by 40 px (clipped to the window) -> quintile strata over the cell's items; c2 = distance from the crop centre to the
nearest labelled px (reported only). MEMORY_matched = sum_b w_b (own mean_b - held mean_b), w_b = own weight in b (per draw); strata without held-out weight dropped (weight reported).
Draws: own places and held-out places redrawn separately (seeds 7931 / 7932), 2,000 draws; pass rate = share of draws with draw + (hi - point) < .05, as PREREG_PLACE.
"""
import argparse, json, os, sys, time
import cv2, numpy as np
sys.path.insert(0, 'LABS/LAB_HALO_0211/code'); import halo_ctrl as HC
NB, BAR = 2000, .05; g = lambda z: f'{z[0]:+.3f} [{z[1]:+.3f}, {z[2]:+.3f}]'
def face(v):
    pt, lo, hi = HC.ci(v); return dict(est=[pt, lo, hi], rate=float(np.mean(v[1:] + (hi - pt) < BAR)), rate2=float(np.mean((v[1:] + (hi - pt) < BAR) & (v[1:] - (pt - lo) > -BAR))))
def main(a):
    sys.path[:0] = [HC.FN, HC.F4]; import a3data as A, items3
    cg5, px, a2, run = A.frozen(); O = dict(code=HC.md5f(os.path.abspath(__file__)), prereg=HC.md5f('LABS/LAB_HALO_0211/place/PREREG_MATCH.md'), cells={}); t0 = time.time(); TX = []
    def P(*x): print(*x, flush=True); TX.append(' '.join(map(str, x)))
    for arg in a.cells:
        c, fz = arg.split(':'); Z = dict(np.load(fz)); assert str(Z['cell']) == c; d = f'{a.ink}/ink_{c}'; J = json.load(open(f'{d}/INK.json')); assert not J['dry'] and J['split_md5'] == A.md5f(a.split)
        D = A.Data(a.pack, int(c[0])); P_ = items3.cg5.Pack(a.pack, int(c[0]), 'train'); assert P_.names == D.names; I = np.load(f'{d}/ITEMS3_{c}.npz')['items']; n = len(I); assert n == len(Z['own'])
        hw = np.array([P_.names[int(r[6])] for r in I]); assert (np.array([str(D.seg[h]) for h in hw]) == Z['hp'].astype(str)).all(), 'REFUSED: items do not match the place npz'
        c1, c2 = np.full(n, np.nan), np.full(n, np.nan)
        for h in sorted(set(hw)):
            L = np.asarray(D.T(h)) >= 64; H, W = L.shape; dt = cv2.distanceTransform((~L).astype(np.uint8), cv2.DIST_L2, 5) if L.any() else np.full((H, W), 9999., np.float32)
            for i in np.flatnonzero(hw == h):
                y, x = int(I[i][7]), int(I[i][8]); c1[i] = L[max(y - 40, 0):min(y + 200, H), max(x - 40, 0):min(x + 200, W)].mean(); c2[i] = float(dt[min(y + 80, H - 1), min(x + 80, W - 1)])
        del D, P_
        own, hp, M, RD = Z['own'], Z['hp'].astype(str), Z['MEMV'], [str(r) for r in Z['RD']]
        e = np.unique(np.quantile(c1, [.2, .4, .6, .8])); s = np.searchsorted(e, c1, side='left'); ns = int(s.max()) + 1
        oi, hi_ = np.flatnonzero(own), np.flatnonzero(~own); Wo, Wh = HC.draws(hp[oi], NB, 7931), HC.draws(hp[hi_], NB, 7932)
        C = O['cells'][c] = dict(place_npz=HC.md5f(fz), strata_edges=e.tolist(), n_strata=ns, own_per_stratum=[int((own & (s == k)).sum()) for k in range(ns)], held_per_stratum=[int((~own & (s == k)).sum()) for k in range(ns)],
                                 c1_mean=dict(own=float(c1[own].mean()), held=float(c1[~own].mean())), c2_median=dict(own=float(np.median(c2[own])), held=float(np.median(c2[~own]))), readers={})
        P(f'\n=== {c}: {own.sum()} own items on {len(set(hp[own]))} places, {(~own).sum()} held-out on {len(set(hp[~own]))}; c1 (labelled share around the spot) mean own {C["c1_mean"]["own"]:.4f} vs held {C["c1_mean"]["held"]:.4f}; '
          f'c2 (px to nearest label) median own {C["c2_median"]["own"]:.0f} vs held {C["c2_median"]["held"]:.0f}')
        P(f'  strata (c1 edges {", ".join(f"{v:.4f}" for v in e)}): own {C["own_per_stratum"]}, held {C["held_per_stratum"]}')
        for k, r in enumerate(RD):
            m = M[:, k]; ok = ~np.isnan(m); mo, mh = np.where(ok[oi], m[oi], 0.), np.where(ok[hi_], m[hi_], 0.); Wo_, Wh_ = Wo * ok[oi], Wh * ok[hi_]
            un = Wo_ @ mo / Wo_.sum(1) - Wh_ @ mh / Wh_.sum(1); num, wsum, drop = np.zeros(NB + 1), np.zeros(NB + 1), np.zeros(NB + 1)
            for b in range(ns):
                so, sh = s[oi] == b, s[hi_] == b; wo, wh = (Wo_ * so).sum(1), (Wh_ * sh).sum(1); keep = (wo > 0) & (wh > 0)
                diff = np.where(keep, (Wo_ * so) @ mo / np.maximum(wo, 1e-12) - (Wh_ * sh) @ mh / np.maximum(wh, 1e-12), 0.); num += np.where(keep, wo * diff, 0.); wsum += np.where(keep, wo, 0.); drop += np.where(keep, 0., wo)
            mt = num / wsum; U, Mt = face(un), face(mt); C['readers'][r] = dict(unmatched=U, matched=Mt, dropped_own_weight=float(drop[0] / (wsum[0] + drop[0])))
            P(f'  {r:8s} unmatched {g(U["est"])} one-sided {100 * U["rate"]:.0f}% TWO-SIDED {100 * U["rate2"]:.0f}% | MATCHED {g(Mt["est"])} one-sided {100 * Mt["rate"]:.0f}% TWO-SIDED {100 * Mt["rate2"]:.0f}%' + (f' (own weight dropped {100 * C["readers"][r]["dropped_own_weight"]:.1f}%)' if drop[0] > 0 else ''))
        P(f'  ({time.time() - t0:.0f} s)')
    json.dump(O, open(a.out, 'w'), indent=1); open(a.out[:-5] + '.txt', 'w').write('\n'.join(TX) + '\n')
if __name__ == '__main__':
    p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'ink', 'out')]; p.add_argument('cells', nargs='+'); main(p.parse_args())

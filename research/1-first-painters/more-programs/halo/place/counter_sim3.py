"""lab place COUNTER POST HOC halo variants (not pre-registered; predictions in chain.log before running): X as counter_sim2; XH = X and outside every other crop's 4 px halo (swap4's rule, labelled in all crops or none); XP = X, the bare label dropped per crop where the px is inside that crop's 4 px halo; a px left with no bare label is dropped entirely (ink label too). Same letters, seeds and cover as counter_sim.py.
Original header: lab place follow-up COUNTER (place/PREREG_COUNTER.md): ideal memorisers on simulated spots, from training LABELS only (real 0814 letter outlines, cell 1B ITEMS3).
Schemes USUAL / PAIR / SWAP / COUNTER-k; memorisers AG (image-agnostic: ink share of the crops labelling p) and AW (image-aware: 0 where p's bare state was labelled, else 1).
"""
import argparse, json, os, sys, time
import cv2, numpy as np
from scipy.signal import fftconvolve
from scipy.stats import rankdata
sys.path.insert(0, 'LABS/LAB_HALO_0211/code'); import halo_ctrl as HC
S = 160
def auc(f, pos, neg):
    a, b = f[pos], f[neg]; r = rankdata(np.concatenate([a, b])); return float((r[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b)))
def far(K): return cv2.distanceTransform((~K).astype(np.uint8), cv2.DIST_L2, 5) > 8
def put(m, y, x):
    o = np.zeros((S, S), bool); h, w = m.shape; o[y:y + h, x:x + w] = m; return o
def memory(f, items): return [auc(f, K, far(K)) - .5 for K in items]
def main(a):
    sys.path[:0] = [HC.FN, HC.F4]; import a3data as A, items3
    cg5, px, a2, run = A.frozen(); P = items3.cg5.Pack(a.pack, 1, 'train'); I = np.load(f'{a.ink}/ink_1B/ITEMS3_1B.npz')['items']; rng = np.random.default_rng(7961); t0 = time.time()
    sel = [i for i in range(len(I)) if str(P.w[int(I[i][6])]['sample']) == 'PHerc0814']; sel = list(rng.permutation(sel)[:1500]); L = []
    for i in sel:
        K = items3.outline(P, I[i])[0]; ys, xs = np.nonzero(K)
        if len(ys) < 60: continue
        L.append(K[ys.min():ys.max() + 1, xs.min():xs.max() + 1].copy())
    cen = lambda m: put(m, (S - m.shape[0]) // 2, (S - m.shape[1]) // 2); halo = lambda m: cv2.dilate(m.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0   # 4 px halo
    R = {}; info = {}
    def rec(name, ag, aw):
        R.setdefault(name, {'AG': [], 'AW': []}); R[name]['AG'] += ag; R[name]['AW'] += aw
    for s in range(a.spots):
        A_ = cen(L[rng.integers(len(L))])
        # USUAL: one crop, A = 1, rest 0
        rec('USUAL', memory(A_.astype(float), [A_]), memory(np.where(A_, 1., 0.), [A_]))   # AW: bare state of background labelled (0) -> 0; A never seen bare -> 1
        # PAIR: + bare twin (all 0): AG = A .5 / background 0; AW: everything's bare state labelled -> all 0
        rec('PAIR', memory(np.where(A_, .5, 0.), [A_]), memory(np.zeros((S, S)), [A_]))
        # SWAP: B = another letter shifted up to 40 px, both keep >= 60 own px; labels A-only / B-only outside the other's halo
        for _ in range(50):
            m = L[rng.integers(len(L))]; dy, dx = rng.integers(-40, 41, 2); y0, x0 = (S - m.shape[0]) // 2 + dy, (S - m.shape[1]) // 2 + dx
            if y0 < 0 or x0 < 0 or y0 + m.shape[0] > S or x0 + m.shape[1] > S: continue
            B = put(m, y0, x0); Ao, Bo = A_ & ~halo(B), B & ~halo(A_)
            if Ao.sum() >= 60 and Bo.sum() >= 60: break
        else: continue
        lab = Ao | Bo; ag = np.full((S, S), .5); ag[Ao] = .5; ag[Bo] = .5          # each labelled px ink in exactly 1 of its 2 crops; unlabelled -> global share .5
        aw = np.where(lab, 0., 1.)                                                   # A-only bare in crop B (labelled 0), B-only bare in crop A (labelled 0); the rest never labelled
        rec('SWAP', memory(ag, [A_]), memory(aw, [A_]))
        # COUNTER-k: greedy cover with real letters, dealt round-robin into k crops, every px labelled in every crop
        unc = np.ones((S, S), bool); placed = []
        for _ in range(120):
            m = L[rng.integers(len(L))]; sc = fftconvolve(unc.astype(float), m[::-1, ::-1].astype(float), 'valid'); y, x = np.unravel_index(np.argmax(sc), sc.shape)
            if sc[y, x] < .5 * m.sum(): continue
            M = put(m, y, x); placed.append(M); unc &= ~M
            if unc.mean() < .03: break
        cov = np.sum(placed, 0)
        for k in (4, 6, 8):
            crops = [np.any([placed[j] for j in range(i, len(placed), k)], 0) if len(placed) > i else np.zeros((S, S), bool) for i in range(k)]; c = np.sum(crops, 0)
            items = [placed[j] for j in range(0, len(placed), max(1, len(placed) // 6))][:6]   # up to 6 letters per spot as items
            one = c == 1; pi_x = 1. / k                                                 # X: labelled only where ink in exactly 1 of k crops -> every labelled px has ink share 1/k = the global share
            rec(f'X-{k}', memory(np.full((S, S), pi_x), items), memory(np.where(one, 0., 1.), items))
            H = np.stack([halo(x) for x in crops]); own = np.argmax(np.stack(crops), 0); oth = H.copy(); oth[own, np.arange(S)[:, None], np.arange(S)[None, :]] = False   # other crops' halos only
            xh = one & ~oth.any(0); rec(f'XH-{k}', memory(np.full((S, S), pi_x), items), memory(np.where(xh, 0., 1.), items))
            m = np.where(one, (~oth).sum(0) - 1, 0)                                      # crops (other than the owner) whose halo misses p: bare labels kept there
            lp = one & (m >= 1); g = float(lp.sum() / (lp.sum() + m[lp].sum())) if lp.any() else pi_x
            rec(f'XP-{k}', memory(np.where(lp, 1. / (1 + np.maximum(m, 1)), g), items), memory(np.where(lp, 0., 1.), items))
            for nm, L_ in ((f'X-{k}', one), (f'XH-{k}', xh), (f'XP-{k}', lp)): info.setdefault(nm + ' labelled', []).append(float(L_.mean()))
            for nm in (f'X-{k}', f'XH-{k}', f'XP-{k}'):
                d = info.setdefault(nm, {'gap': [], 'double': [], 'ink_share': [], 'letters': []})
                d['gap'].append(float((c == 0).mean())); d['double'].append(float((c >= 2).mean())); d['ink_share'].append(float(np.mean([x.mean() for x in crops]))); d['letters'].append(len(placed))
    O = dict(code=HC.md5f(os.path.abspath(__file__)), prereg=HC.md5f('LABS/LAB_HALO_0211/place/PREREG_COUNTER.md'), letters=len(L), spots=a.spots, schemes={})
    for nm, v in R.items():
        O['schemes'][nm] = {m: dict(mean=float(np.mean(x)), sd=float(np.std(x)), n=len(x), ci=[float(np.mean(x) - 1.96 * np.std(x) / np.sqrt(len(x))), float(np.mean(x) + 1.96 * np.std(x) / np.sqrt(len(x)))]) for m, x in v.items()}
        if nm in info: O['schemes'][nm]['cover'] = {k: float(np.mean(x)) for k, x in info[nm].items()}
        if nm + ' labelled' in info: O['schemes'][nm]['labelled_share'] = float(np.mean(info[nm + ' labelled']))
        q = O['schemes'][nm]; print(f'{nm:10s} AG {q["AG"]["mean"]:+.3f} [{q["AG"]["ci"][0]:+.3f}, {q["AG"]["ci"][1]:+.3f}] | AW {q["AW"]["mean"]:+.3f} [{q["AW"]["ci"][0]:+.3f}, {q["AW"]["ci"][1]:+.3f}] | n {q["AG"]["n"]}'
              + (f' | labelled {100 * q["labelled_share"]:.1f}%' if 'labelled_share' in q else '') + (f' | gap {100 * q["cover"]["gap"]:.1f}%, double-covered {100 * q["cover"]["double"]:.1f}%, ink share a crop {100 * q["cover"]["ink_share"]:.1f}%, letters a spot {q["cover"]["letters"]:.0f}' if 'cover' in q else ''), flush=True)
    print(f'{len(L)} real 0814 letter outlines; {time.time() - t0:.0f} s'); json.dump(O, open(a.out, 'w'), indent=1)
if __name__ == '__main__':
    p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'ink', 'out')]; p.add_argument('--spots', type=int, default=300); main(p.parse_args())

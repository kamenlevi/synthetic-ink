"""lab place (the lead lab; the test rulesc57a78 section 2, 'faces + controls by lab place'). Report-only, training halves, CPU only, no LIST_ea1 / V2, no reader weights.
QUESTION: with their DEFAULT bars, do the four faces of the place test pass a reader that cannot use place by construction, and fail readers built to use it, on this data?

PROXY READERS work on the depth-weighted window image a = q0 . (V - median) / IQR (fit_paintv's measure image; window statistics from px.norm_stats).
Every answer is smoothed by px.smooth (sigma 1.5), as GLASS33 does.
  G0     untrained difference of Gaussians, blur(a, 1) - blur(a, 6). No training and no position input, so it cannot use place.   KNOWN-GOOD for every face
  MEMx   G0 + x * sG * freq    freq = share of OWN-place items whose outline K covered that window pixel (the census's pixel memory)      KNOWN-BAD for MEMORY
  POSx   G0 + x * sG * prior   prior = mean outline K of own items in crop coordinates (answers where labels usually sit in a crop)     KNOWN-BAD for CROP POSITION
  CTXx   G0 + x * sG * ctx     ctx = labelled ink (t >= 64) in a 12-40 px ring, divided by .25, clipped to 1 (an oracle 'writing is here') KNOWN-BAD for LETTER PLACE
  BLIND  sG * ctx              context only, no ink filter                                                                               KNOWN-BAD for INK FLOOR
  sG = sd of the smoothed G0 over the window's blank px (px.allow_of), so x is in G0-noise units.
  POS has no window-wide answer, so it is not scored on the two letter faces.

FACES, on the scales of the painter lab's code: gate4.auc for MEMORY and CROP POSITION; GLASS33's score for the two letter faces.
  MEMORY         AUC of the answer on the UNPAINTED host crop of an item (K against crop papyrus > 8 px from K) minus .5. Own-place items minus held-out-place items.
                 The places of the cell's items (the host window's place) are split half and half by a seeded permutation (7910). 'Own' = the places the proxy 'trained' on.
  CROP POSITION  The mean answer over the unpainted host crops of held-out items (bare crops). Its AUC against each own item's K (K against > 8 px) minus .5.
  LETTER PLACE   The own place with K + m (m = 8 px) filled by a donor bare spot of the same window, scored on K. Minus the same donor fill pasted at a target bare spot of the same window.
                 Donor and target are maskx's first two 'any' spots (then 'near'). Score = smoothed answer on K ranked among the window's blank px, mean over K (GLASS33).
  INK FLOOR      The real letter's K + m pasted at the target spot, minus the donor fill there (same mask, same seam).
  Each modified crop is pasted into its window, with 40 px of window round the 160 px crop, before the answer is taken.

BOOTSTRAP: places are redrawn, 2,000 draws.
  MEMORY: own and held-out are redrawn independently (seeds 7911, 7912). CROP POSITION: seed 7911. Letter faces: seed 7913.
  A pass rate over resamples takes each draw's estimate with the full-sample interval's half-widths. That is an approximation, filed in PREREG_PLACE.md.
"""
import argparse, json, os, sys, time
import cv2, numpy as np
from scipy.stats import rankdata
sys.path.insert(0, 'LABS/LAB_HALO_0211/code'); import halo_ctrl as HC
FN, F4 = HC.FN, HC.F4; UNIT, LAWS = 'e86df84be059ccf3b7feed08273bd655', 'fe30d6a4ce5b68ffb905a63b9f6b32ef'
MPX, PAD, NB = 8, 40, 2000; DIAL = dict(MEM=(0.5, 1, 2, 4), POS=(0.25, 0.5, 1, 2), CTX=(0.5, 1, 2, 4))
RD = ['G0'] + [f'{k}{v:g}' for k, vs in DIAL.items() for v in vs] + ['BLIND']; WIN_RD = [k for k in RD if not k.startswith('POS')]
BARS = dict(MEMORY=.05, CROP_POSITION=.02, LETTER_PLACE=.02)
def ring(lo=12, hi=40):
    y, x = np.mgrid[-hi:hi + 1, -hi:hi + 1]; d = np.hypot(y, x); k = ((d > lo) & (d <= hi)).astype(np.float32); return k / k.sum()
def auc(s, pos, neg):
    a, b = s[pos], s[neg]
    if len(a) < 30 or len(b) < 30: return np.nan
    r = rankdata(np.concatenate([a, b])); return float((r[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b)))
def main(a):
    assert HC.md5f(f'{FN}/fit_paintv.py') == HC.FIT_MD5, 'REFUSED: fit_paintv.py is not 099a8457'
    sys.path[:0] = [FN, F4]; import a3data as A, items3, diag_ct as DC
    cv2.setNumThreads(2); cg5, px, a2, run = A.frozen(); t0 = time.time()
    Z = dict(np.load(a.npz)); Q = dict(np.load(a.maskx)); assert (Z['item'] == Q['item']).all(); c = str(Z['cell']); f = int(c[0]); d = f'{a.ink}/ink_{c}'
    J = json.load(open(f'{d}/INK.json')); assert not J['dry'] and J['split_md5'] == A.md5f(a.split) and A.md5f(f'{d}/LAWS.json') == LAWS, 'REFUSED: not the set fit_paintv uses'
    e_ = os.environ['LE_DIALS']; assert A.md5f(f'{e_}/unit.npy') == UNIT, 'REFUSED: other dials'; w = DC.lean(np.load(f'{e_}/unit.npy'))[0]
    D = A.Data(a.pack, f); P = items3.cg5.Pack(a.pack, f, 'train'); assert P.names == D.names; I = np.load(f'{d}/ITEMS3_{c}.npz')['items']; n = len(I); assert n == 5120
    hw = np.array([P.names[int(r[6])] for r in I]); hp = np.array([str(D.seg[h]) for h in hw]); up = np.unique(hp)
    own_p = set(up[np.random.default_rng(7910).permutation(len(up))[:len(up) // 2]]); own = np.isin(hp, list(own_p))
    KS = []; prior = np.zeros((160, 160))
    for i, r in enumerate(I):
        K = items3.outline(P, r)[0]; assert K.sum() == r[9]; KS.append(np.packbits(K))
        if own[i]: prior += K
    prior /= own.sum(); unK = lambda i: np.unpackbits(KS[i])[:25600].reshape(160, 160).astype(bool)
    print(f'{c}: {n} items, {len(up)} item places ({len(own_p)} own, {len(up) - len(own_p)} held-out), own items {own.sum()}; loaded in {time.time() - t0:.0f} s', flush=True)
    sm = px.smooth; RK = ring(); img = lambda V, st: np.tensordot(w, (np.asarray(V, np.float32) - st[0]) / st[1], 1)
    g0 = lambda x: cv2.GaussianBlur(x, (0, 0), 1.0) - cv2.GaussianBlur(x, (0, 0), 6.0); SPR = sm(prior.astype(np.float32))
    wins = sorted(set(hw) | set(Z['win'].astype(str)))
    if a.limit: wins = wins[:a.limit]
    MEMV = np.full((n, len(RD)), np.nan); MP = np.zeros((len(RD), 160, 160)); nmp = 0; nl = len(Z['item']); LP = np.full((nl, len(WIN_RD)), np.nan); IF = np.full((nl, len(WIN_RD)), np.nan)
    spot_kind = np.full(nl, '', dtype='<U8'); SG_ = {}
    for wi, nm in enumerate(wins):
        V = D.V(nm); T = np.asarray(D.T(nm)); pp = np.asarray(D.P(nm)); st = px.norm_stats(D, [nm])[0]; H, W = T.shape
        SG = sm(g0(img(V, st))); bl = px.allow_of(T, pp); sG = float(SG[bl].std()); SG_[nm] = sG
        CT = sm(np.clip(cv2.filter2D((T >= 64).astype(np.float32), -1, RK) / .25, 0, 1))
        hit = np.flatnonzero(hw == nm); fK = np.zeros((H, W), np.float32); fC = np.zeros((H, W), np.float32)
        for i in hit[own[hit]]:
            y, x = int(I[i][7]), int(I[i][8]); fK[y:y + 160, x:x + 160] += unK(i); fC[y:y + 160, x:x + 160] += 1
        FR = sm(fK / np.maximum(fC, 1))
        maps = {'G0': SG, 'BLIND': sG * CT} | {f'MEM{v:g}': SG + v * sG * FR for v in DIAL['MEM']} | {f'CTX{v:g}': SG + v * sG * CT for v in DIAL['CTX']}
        sb = {k: np.sort(m[bl]) for k, m in maps.items()}
        for i in hit:                                                                             # MEMORY and CROP POSITION: unpainted host crops
            y, x = int(I[i][7]), int(I[i][8]); K = unK(i); sd = cv2.distanceTransform((~K).astype(np.uint8), cv2.DIST_L2, 5); neg = (sd > MPX) & pp[y:y + 160, x:x + 160]
            for k_, r_ in enumerate(RD):
                s = maps[r_][y:y + 160, x:x + 160] if r_ in maps else SG[y:y + 160, x:x + 160] + float(r_[3:]) * sG * SPR
                MEMV[i, k_] = auc(s, K, neg) - .5
                if not own[i]: MP[k_] += s
            nmp += int(not own[i])
        for j in np.flatnonzero(Z['win'].astype(str) == nm):                                    # LETTER PLACE and INK FLOOR
            r = I[int(Z['item'][j])]; y, x = int(r[4]), int(r[5]); K = items3.outline(P, r)[0]; sd = cv2.distanceTransform((~K).astype(np.uint8), cv2.DIST_L2, 5); Km = K | (sd <= MPX)
            sp = [tuple(map(int, q)) for q in Q['pos_any'][j] if q[0] >= 0]; kind = 'any'
            if len(sp) < 2: sp = sp + [tuple(map(int, q)) for q in Q['pos_near'][j] if q[0] >= 0]; kind = 'any+near'
            if len(sp) < 2: spot_kind[j] = 'none'; continue
            spot_kind[j] = kind; (dy, dx), (ty, tx) = sp[0], sp[1]; own_c, don_c, tgt_c = (np.asarray(V[:, p:p + 160, q:q + 160]) for p, q in ((y, x), (dy, dx), (ty, tx)))
            def score(Y, X, crop):
                y0, y1, x0, x1 = max(Y - PAD, 0), min(Y + 160 + PAD, H), max(X - PAD, 0), min(X + 160 + PAD, W); v = np.array(V[:, y0:y1, x0:x1]); s_ = (slice(Y - y0, Y - y0 + 160), slice(X - x0, X - x0 + 160))
                v[(slice(None),) + s_] = crop; g = sm(g0(img(v, st)))[s_]; o = []
                for r_ in WIN_RD:
                    if r_ == 'G0': m = g
                    elif r_ == 'BLIND': m = sG * CT[Y:Y + 160, X:X + 160]
                    elif r_.startswith('MEM'): m = g + float(r_[3:]) * sG * FR[Y:Y + 160, X:X + 160]
                    else: m = g + float(r_[3:]) * sG * CT[Y:Y + 160, X:X + 160]
                    o.append(float(px.rank_in(sb[r_], m[K]).mean()))
                return np.array(o)
            ownfill = own_c.copy(); ownfill[:, Km] = don_c[:, Km]; tgtfill = tgt_c.copy(); tgtfill[:, Km] = don_c[:, Km]; tgtink = tgt_c.copy(); tgtink[:, Km] = own_c[:, Km]
            sf = score(ty, tx, tgtfill); LP[j] = score(y, x, ownfill) - sf; IF[j] = score(ty, tx, tgtink) - sf
        print(f'{c}: window {wi + 1}/{len(wins)} {nm}: {len(hit)} items, {int((Z["win"].astype(str) == nm).sum())} letters, sG {sG:.3f}, {time.time() - t0:.0f} s', flush=True)
    MP /= max(nmp, 1); CPV = np.full((n, len(RD)), np.nan)
    for i in np.flatnonzero(own & ~np.isnan(MEMV[:, 0])):
        K = unK(i); sd = cv2.distanceTransform((~K).astype(np.uint8), cv2.DIST_L2, 5); neg = sd > MPX
        for k_ in range(len(RD)): CPV[i, k_] = auc(MP[k_], K, neg) - .5
    np.savez_compressed(a.out, MEMV=MEMV, CPV=CPV, LP=LP, IF=IF, own=own, hp=hp, item_place=hp, letter_place=Z['place'], letter_item=Z['item'], spot_kind=spot_kind, RD=np.array(RD), WIN_RD=np.array(WIN_RD),
                        prior=prior, MP=MP, cell=np.array(c), wins=np.array(wins), code=np.array(HC.md5f(os.path.abspath(__file__))), npz=np.array(HC.md5f(a.npz)), maskx=np.array(HC.md5f(a.maskx)))
    print(f'{c}: done, {int((~np.isnan(MEMV[:, 0])).sum())} items scored ({int((own & ~np.isnan(MEMV[:, 0])).sum())} own), letters {int((~np.isnan(LP[:, 0])).sum())} of {nl} '
          f'(spots: {dict(zip(*np.unique(spot_kind, return_counts=True)))}), {time.time() - t0:.0f} s', flush=True)
if __name__ == '__main__':
    p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'ink', 'npz', 'maskx', 'out')]; p.add_argument('--limit', type=int, default=0); main(p.parse_args())

"""lab place amendment 1 (the test rules: the FILL ALONE line beside LETTER PLACE, letters only. Report-only.
FILL ALONE = the donor fill at the bare target, minus that target untouched, scored on K. Same readers, spots, windows and score as place_faces.py.
LETTER PLACE and INK FLOOR are recomputed here and must equal place_faces' arrays exactly (else REFUSED: the two would not be the same test).
"""
import argparse, json, os, sys, time
import cv2, numpy as np
sys.path.insert(0, 'LABS/LAB_HALO_0211/code'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import halo_ctrl as HC, place_faces as PF
def main(a):
    assert HC.md5f(f'{HC.FN}/fit_paintv.py') == HC.FIT_MD5; sys.path[:0] = [HC.FN, HC.F4]; import a3data as A, items3, diag_ct as DC
    cv2.setNumThreads(2); cg5, px, a2, run = A.frozen(); t0 = time.time(); R0 = dict(np.load(a.place)); assert str(R0['code']) == HC.md5f(PF.__file__), 'REFUSED: place_faces.py changed since the run'
    Z = dict(np.load(a.npz)); Q = dict(np.load(a.maskx)); assert (Z['item'] == Q['item']).all(); c = str(Z['cell']); f = int(c[0]); d = f'{a.ink}/ink_{c}'
    J = json.load(open(f'{d}/INK.json')); assert not J['dry'] and J['split_md5'] == A.md5f(a.split) and A.md5f(f'{d}/LAWS.json') == PF.LAWS
    e_ = os.environ['LE_DIALS']; assert A.md5f(f'{e_}/unit.npy') == PF.UNIT; w = DC.lean(np.load(f'{e_}/unit.npy'))[0]
    D = A.Data(a.pack, f); P = items3.cg5.Pack(a.pack, f, 'train'); assert P.names == D.names; I = np.load(f'{d}/ITEMS3_{c}.npz')['items']; n = len(I); assert n == 5120
    hw = np.array([P.names[int(r[6])] for r in I]); hp = np.array([str(D.seg[h]) for h in hw]); up = np.unique(hp)
    own_p = set(up[np.random.default_rng(7910).permutation(len(up))[:len(up) // 2]]); own = np.isin(hp, list(own_p)); assert (own == R0['own']).all()
    sm = px.smooth; RK = PF.ring(); img = lambda V, st: np.tensordot(w, (np.asarray(V, np.float32) - st[0]) / st[1], 1); g0 = lambda x: cv2.GaussianBlur(x, (0, 0), 1.0) - cv2.GaussianBlur(x, (0, 0), 6.0)
    WR = PF.WIN_RD; nl = len(Z['item']); LP, IF, FILL = (np.full((nl, len(WR)), np.nan) for _ in range(3)); DIAL = PF.DIAL
    wins = sorted(set(hw) | set(Z['win'].astype(str)))
    if a.limit: wins = wins[:a.limit]                                                                # the same window order and limit as place_faces
    for nm in [x for x in wins if x in set(Z['win'].astype(str))]:
        V = D.V(nm); T = np.asarray(D.T(nm)); pp = np.asarray(D.P(nm)); st = px.norm_stats(D, [nm])[0]; H, W = T.shape
        SG = sm(g0(img(V, st))); bl = px.allow_of(T, pp); sG = float(SG[bl].std()); CT = sm(np.clip(cv2.filter2D((T >= 64).astype(np.float32), -1, RK) / .25, 0, 1))
        hit = np.flatnonzero(hw == nm); fK = np.zeros((H, W), np.float32); fC = np.zeros((H, W), np.float32)
        for i in hit[own[hit]]:
            y, x = int(I[i][7]), int(I[i][8]); fK[y:y + 160, x:x + 160] += items3.outline(P, I[i])[0]; fC[y:y + 160, x:x + 160] += 1
        FR = sm(fK / np.maximum(fC, 1)); maps = {'G0': SG, 'BLIND': sG * CT} | {f'MEM{v:g}': SG + v * sG * FR for v in DIAL['MEM']} | {f'CTX{v:g}': SG + v * sG * CT for v in DIAL['CTX']}
        sb = {k: np.sort(m[bl]) for k, m in maps.items()}
        for j in np.flatnonzero(Z['win'].astype(str) == nm):
            r = I[int(Z['item'][j])]; y, x = int(r[4]), int(r[5]); K = items3.outline(P, r)[0]; sd = cv2.distanceTransform((~K).astype(np.uint8), cv2.DIST_L2, 5); Km = K | (sd <= PF.MPX)
            sp = [tuple(map(int, q)) for q in Q['pos_any'][j] if q[0] >= 0]
            if len(sp) < 2: sp = sp + [tuple(map(int, q)) for q in Q['pos_near'][j] if q[0] >= 0]
            if len(sp) < 2: continue
            (dy, dx), (ty, tx) = sp[0], sp[1]; own_c, don_c, tgt_c = (np.asarray(V[:, p:p + 160, q:q + 160]) for p, q in ((y, x), (dy, dx), (ty, tx)))
            def score(Y, X, crop):
                y0, y1, x0, x1 = max(Y - PF.PAD, 0), min(Y + 160 + PF.PAD, H), max(X - PF.PAD, 0), min(X + 160 + PF.PAD, W); v = np.array(V[:, y0:y1, x0:x1]); s_ = (slice(Y - y0, Y - y0 + 160), slice(X - x0, X - x0 + 160))
                v[(slice(None),) + s_] = crop; g = sm(g0(img(v, st)))[s_]; o = []
                for r_ in WR:
                    if r_ == 'G0': m = g
                    elif r_ == 'BLIND': m = sG * CT[Y:Y + 160, X:X + 160]
                    elif r_.startswith('MEM'): m = g + float(r_[3:]) * sG * FR[Y:Y + 160, X:X + 160]
                    else: m = g + float(r_[3:]) * sG * CT[Y:Y + 160, X:X + 160]
                    o.append(float(px.rank_in(sb[r_], m[K]).mean()))
                return np.array(o)
            ownfill = own_c.copy(); ownfill[:, Km] = don_c[:, Km]; tgtfill = tgt_c.copy(); tgtfill[:, Km] = don_c[:, Km]; tgtink = tgt_c.copy(); tgtink[:, Km] = own_c[:, Km]
            sf = score(ty, tx, tgtfill); LP[j] = score(y, x, ownfill) - sf; IF[j] = score(ty, tx, tgtink) - sf; FILL[j] = sf - score(ty, tx, tgt_c.copy())
    assert np.array_equal(np.isnan(LP), np.isnan(R0['LP'])) and np.allclose(LP, R0['LP'], atol=1e-12, equal_nan=True) and np.allclose(IF, R0['IF'], atol=1e-12, equal_nan=True), 'REFUSED: LETTER PLACE / INK FLOOR differ from place_faces'
    np.savez_compressed(a.out, FILL=FILL, LP=LP, IF=IF, cell=np.array(c), WIN_RD=np.array(WR), letter_place=Z['place'], code=np.array(HC.md5f(os.path.abspath(__file__))), place=np.array(HC.md5f(a.place)))
    print(f'{c}: FILL ALONE on {int((~np.isnan(FILL[:, 0])).sum())} letters; LETTER PLACE / INK FLOOR equal to place_faces; {time.time() - t0:.0f} s', flush=True)
if __name__ == '__main__':
    p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'ink', 'npz', 'maskx', 'place', 'out')]; p.add_argument('--limit', type=int, default=0); main(p.parse_args())

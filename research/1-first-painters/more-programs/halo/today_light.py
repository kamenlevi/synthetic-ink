"""lab halo TODAY-MM with a LIGHT loader (memory fix; same measure as today_mm.py 61b76860, PREREG_TODAY.md 7d3818b3).
gate4.Ink (main4so.Ink + screen_le.Ink) loads all 5,120 painted items of a cell plus two Packs: its load peaked at 4.17-4.30 GB, over the 4 GB cap.
Here only the needed items are read, exactly as main4so.Ink reads them (same files, same md5 checks, same slices), with screen_le.Ink's K and V2 dials
and gate4.Ink.level(): D_A3_{c}_{a:05d}.npz chunks of 128 items (md5 against PAINT_A3_{c}.json), x = d[:, off[j]:off[j + 1]], shape (17, M.sum()),
K.sum() == item[9]; level = (q0 @ e)[K[M]].mean() / iqr(host window); scroll = Pack.w[item[3]]['sample']; host = Pack.names[item[6]].
Validation: the output must equal today_mm.py's G.Ink outputs (runs/today_1A.npz, runs/today_0B.npz) array for array (else the loader is wrong).
"""
import argparse, json, os, sys, time
import cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import halo_ctrl as HC          #
FN, F4 = HC.FN, HC.F4; UNIT, V2, LAWS = 'e86df84be059ccf3b7feed08273bd655', '389b632c04c7b681a8009713cf0ca376', 'fe30d6a4ce5b68ffb905a63b9f6b32ef'
def main(a):
    assert HC.md5f(f'{FN}/fit_paintv.py') == HC.FIT_MD5, 'REFUSED: fit_paintv.py is not 099a8457'
    sys.path[:0] = [FN, F4]; import a3data as A, items3, diag_ct as DC
    Z = dict(np.load(a.npz)); c = str(Z['cell']); f = int(c[0]); cv2.setNumThreads(1); cg5, px, a2, run = A.frozen(); t0 = time.time(); D = A.Data(a.pack, f); d = f'{a.ink}/ink_{c}'
    J = json.load(open(f'{d}/INK.json')); PJ = json.load(open(f'{d}/A3_{c}/PAINT_A3_{c}.json')); n = PJ['items']
    assert not J['dry'] and not PJ['dry'] and PJ['complete'] and n == 5120 and J['split_md5'] == A.md5f(a.split) and A.md5f(f'{d}/LAWS.json') == LAWS, 'REFUSED: not the painted set main4so.Ink accepts'
    e_ = os.environ['LE_DIALS']; assert A.md5f(f'{e_}/unit.npy') == UNIT and A.md5f(f'{e_}/V2.json') == V2, 'REFUSED: other dials'; V = json.load(open(f'{e_}/V2.json')); w = DC.lean(np.load(f'{e_}/unit.npy'))[0]
    I = np.load(f'{d}/ITEMS3_{c}.npz')['items']; P = items3.cg5.Pack(a.pack, f, 'train'); assert P.names == D.names; print(f'{c}: loaded in {time.time() - t0:.0f} s', flush=True)
    ch = {}; iqr = {}; cut = lambda x, y, z: np.array(x[..., y:y + 160, z:z + 160])
    def delta(i):
        a0 = (i // 128) * 128; b = f'D_A3_{c}_{a0:05d}.npz'
        if b not in ch:
            ch.clear(); assert A.md5f(f'{d}/A3_{c}/{b}') == PJ['files'][b], 'REFUSED: painted file changed'; y = np.load(f'{d}/A3_{c}/{b}'); assert int(y['first']) == a0 and y['d'].dtype == np.int16; ch[b] = (y['d'], y['off'])
        dd, of = ch[b]; j = i - a0; return dd[:, of[j]:of[j + 1]].copy()
    O = {k: [] for k in ('TODAY_bl', 'REAL_m', 'BLANK_m', 'TODAY_m', 'n_m')}; order = np.argsort(Z['item'], kind='stable'); R = [None] * len(order)      # chunk by chunk; output in the npz's order
    for j in order:
        i = int(Z['item'][j]); r = I[i]; s, h = P.names[r[3]], P.names[r[6]]; assert s == Z['win'][j] and h == Z['host'][j]; K, M, _ = items3.outline(P, r); x = delta(i); assert x.shape == (17, M.sum()) and K.sum() == r[9]
        X, B = cut(D.V(s), r[4], r[5]), cut(D.V(h), r[7], r[8]); sd = cv2.distanceTransform((~K).astype(np.uint8), cv2.DIST_L2, 5) - cv2.distanceTransform(K.astype(np.uint8), cv2.DIST_L2, 5)
        al, bl = HC.far(cut(D.T(s), r[4], r[5]), cut(D.P(s), r[4], r[5]), sd), HC.far(cut(D.T(h), r[7], r[8]), cut(D.P(h), r[7], r[8]), sd); st_s, st_h = px.norm_stats(D, [s])[0], px.norm_stats(D, [h])[0]
        real, blank = HC.num(X, K, sd, al, st_s, w), HC.num(B, K, sd, bl, st_h, w)
        assert np.allclose(real, Z['REAL'][j], atol=1e-9, equal_nan=True) and np.allclose(blank, Z['BLANK'][j], atol=1e-9, equal_nan=True), f'REFUSED: REAL / BLANK differ for item {i}'
        if h not in iqr: iqr[h] = float(px.norm_stats(D, [h])[0][1])
        e = np.asarray(x / 128., np.float32); lv = float((w @ e)[K[M]].mean() / iqr[h]); gr = np.random.default_rng([7801, i]); v = V['S'][P.w[r[3]]['sample']]      # gate4.Ink.level; fit_paintv.py lines 11-12
        assert str(P.w[r[3]]['sample']) == str(Z['scroll'][j])
        e = e * np.clip(max(v['t'] + v['ts'] * gr.standard_normal(), V['floor']) / lv, 0, 12); y = B.copy(); y[:, M] = np.clip(np.rint(y[:, M].astype(np.float32) + e), 0, 255).astype(np.uint8)   # line 23, TODAY
        ok = al & bl
        with np.errstate(all='ignore'): R[j] = (HC.num(y, K, sd, bl, st_h, w), HC.num(X, K, sd, ok, st_s, w), HC.num(B, K, sd, ok, st_h, w), HC.num(y, K, sd, ok, st_h, w), ((ok & (sd > 2) & (sd <= 8)).sum(), (ok & (sd >= 16) & (sd <= 34)).sum()))
    for q in R:
        for k, v_ in zip(('TODAY_bl', 'REAL_m', 'BLANK_m', 'TODAY_m', 'n_m'), q): O[k].append(v_)
    R = {k: np.array(v_) for k, v_ in O.items()}
    np.savez_compressed(a.out, **R, item=Z['item'], cell=np.array(c), code=np.array(HC.md5f(os.path.abspath(__file__))), halo_ctrl=np.array(HC.md5f(HC.__file__)), npz=np.array(HC.md5f(a.npz)))
    print(f'{c}: {len(Z["item"])} letters; median 2-8 ring px through al & bl {int(np.median(R["n_m"][:, 0]))} (16-34: {int(np.median(R["n_m"][:, 1]))}); {time.time() - t0:.0f} s', flush=True)
if __name__ == '__main__':
    p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'ink', 'npz', 'out')]; main(p.parse_args())

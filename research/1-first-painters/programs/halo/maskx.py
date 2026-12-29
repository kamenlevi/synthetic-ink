"""lab halo follow-up MASKX (report-only, after the filed answer): the real letter's EXACT measurement (outline K, its own ring pixels from far(), its window's
median / IQR) placed on bare papyrus of the same window, accepted only where EVERY ring pixel it uses (2-8 and 16-34 px) is papyrus at least 8 px from any
labelled ink and K + 4 px holds no teacher ink (t >= 64). No pixel is dropped, so the measurement is identical; only the ink (and the letter's place) is gone.
Letters = exactly those of halo_ctrl.py's npz (fit_paintv's own selection); REAL is recomputed and must equal the npz's REAL to 1e-9 (else REFUSED).
Spots: NEAR = rings 30-60 ... 160-200 px around the letter (150 tries each); ANY = anywhere in the window (1,500 tries). Up to 8 of each per letter.
No G.Ink load: K comes from items3.outline (the same function screen_le.Ink packs into ink.K). Same inputs as halo_ctrl.py (the checker CHECKED 2cdc808f).
"""
import argparse, hashlib, os, sys, time
FN = 'LABS/first_painters/code/proxy4/next'; F4 = os.path.dirname(FN)
import cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import halo_ctrl as HC          #
ANN = HC.ANN
def main(a):
    sys.path[:0] = [FN, F4]; import a3data as A, items3, diag_ct as DC
    cv2.setNumThreads(1); Z = dict(np.load(a.npz)); c = str(Z['cell']); f = int(c[0]); t0 = time.time(); cg5, px, a2, run = A.frozen(); D = A.Data(a.pack, f); P = items3.cg5.Pack(a.pack, f, 'train'); assert P.names == D.names
    e = os.environ['LE_DIALS']; assert A.md5f(f'{e}/unit.npy') == 'e86df84be059ccf3b7feed08273bd655'; w = DC.lean(np.load(f'{e}/unit.npy'))[0]          # = gate4.Ink.q0
    I = items3.load(f'DISK/prizes_renders/PAINTERS/a3main/ink_{c}', c)[0]; print(f'{c}: loaded in {time.time() - t0:.0f} s', flush=True); cut = lambda x, y, z: np.array(x[..., y:y + 160, z:z + 160]); O = {k: [] for k in ('near', 'any', 'pos_near', 'pos_any', 'real_check')}
    for j, i in enumerate(Z['item']):
        r = I[i]; s = P.names[r[3]]; assert s == Z['win'][j]; K = items3.outline(P, r)[0]; sd = cv2.distanceTransform((~K).astype(np.uint8), cv2.DIST_L2, 5) - cv2.distanceTransform(K.astype(np.uint8), cv2.DIST_L2, 5)
        Ts, Ps = D.T(s), D.P(s); Vs = D.V(s); Tr, Pr = cut(Ts, r[4], r[5]), cut(Ps, r[4], r[5]); al = HC.far(Tr, Pr, sd); st = px.norm_stats(D, [s])[0]; real = HC.num(cut(Vs, r[4], r[5]), K, sd, al, st, w)
        assert np.allclose(real, Z['REAL'][j], atol=1e-9, equal_nan=True), f'REFUSED: REAL differs for item {i}'; O['real_check'].append(real[4])
        need = al & (((sd > 2) & (sd <= 8)) | ((sd >= 16) & (sd <= 34))); kp = float(Pr[K].mean()); H, W_ = Ts.shape
        def ok_at(y, x):
            if not (0 <= y <= H - 160 and 0 <= x <= W_ - 160): return False
            Tc, Pc = Ts[y:y + 160, x:x + 160], Ps[y:y + 160, x:x + 160]
            if ((Tc >= 64) & (sd <= 4)).any() or Pc[K].mean() < kp or not Pc[need].all(): return False
            return bool(HC.far(Tc, Pc, sd)[need].all())
        for kind, seed in (('near', 7850), ('any', 7860)):
            rng = np.random.default_rng([seed, int(i)]); got = []; tries = 750 if kind == 'near' else 1500
            for t in range(tries):
                if len(got) == 8: break
                if kind == 'near': lo, hi = ANN[min(t // 150, 4)]; rho, th = rng.uniform(lo, hi), rng.uniform(0, 2 * np.pi); y, x = int(r[4]) + int(round(rho * np.sin(th))), int(r[5]) + int(round(rho * np.cos(th)))
                else: y, x = int(rng.integers(0, H - 159)), int(rng.integers(0, W_ - 159))
                if (y, x) in got or not ok_at(y, x): continue
                got.append((y, x))
            vals = [HC.num(cut(Vs, y, x), K, sd, al, st, w) for y, x in got]
            O[kind].append(np.array(vals + [[np.nan] * 8] * (8 - len(vals)))); O[f'pos_{kind}'].append(np.array(got + [(-1, -1)] * (8 - len(got))))
        if (j + 1) % 25 == 0: print(f'  {j + 1} letters, {time.time() - t0:.0f} s', flush=True)
    R = {k: np.array(v) for k, v in O.items()}; np.savez_compressed(a.out, **R, item=Z['item'], cell=np.array(c), code=np.array(HC.md5f(os.path.abspath(__file__))), halo_ctrl=np.array(HC.md5f(HC.__file__)), npz=np.array(HC.md5f(a.npz)))
    print(f'{c}: {len(Z["item"])} letters; NEAR spots: letters with none {int(np.isnan(R["near"][:, :, 4]).all(1).sum())}, draws {int((~np.isnan(R["near"][:, :, 4])).sum())}; ANY: letters with none {int(np.isnan(R["any"][:, :, 4]).all(1).sum())}, draws {int((~np.isnan(R["any"][:, :, 4])).sum())}; {time.time() - t0:.0f} s', flush=True)
if __name__ == '__main__':
    p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'npz', 'out')]; main(p.parse_args())

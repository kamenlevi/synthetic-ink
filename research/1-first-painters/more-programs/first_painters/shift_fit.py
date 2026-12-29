"""the painter lab depth-shift fit (READERWORK8 D1 v2 refuter 23:0x: strong ink's robust residual ~ -(d/dl) of the blank depth profile = a sub-layer SHIFT).
Per bank component c: P(l) = mean raw SV over c's ink mask, B(l) = mean background (P - mean residual) on the same px; the shift dz that best maps
B to P: minimise sum_l (P(l) - B(l - dz))^2 over dz in [-3, 3] layers (grid .02, linear interpolation), restricted to layers 4..23.
Also the amplitude-only alternative P ~ B + k (offset) and its residual, so shift vs offset can be compared per component (delta SSE).
NULL: the same fit on c's mask MOVED to teacher-blank papyrus of the same window (bank_null placement rule, local-crop estimator, NM placements).
Output OUT.json: per component {st, tmed, dz_obs, dz_null[], sse_shift, sse_offset}; summary per strength: median dz obs vs null, mean, window-
"""
import sys, json, zlib, numpy as np, cv2
from scipy import ndimage as ndi
from multiprocessing import Pool
B, D, O = sys.argv[1:4]; NM = int(sys.argv[4]) if len(sys.argv) > 4 else 4; NW = int(sys.argv[5]) if len(sys.argv) > 5 else 6
GRID = np.arange(-3, 3.0001, .02); LL = slice(4, 24); MG = 120
def bg(sv, ok):
    out = []
    for s in (12.0, 36.0):
        w = cv2.GaussianBlur(ok.astype(np.float32), (0, 0), s); Bv = np.empty(sv.shape, np.float32)
        for l in range(sv.shape[0]): Bv[l] = cv2.GaussianBlur(sv[l] * ok, (0, 0), s) / np.maximum(w, 1e-3)
        out.append((Bv, w))
    (B12, w12), (B36, _) = out; al = np.clip(w12 / .05, 0, 1)[None]; return al * B12 + (1 - al) * B36
def shiftfit(P, Bp):
    L = len(P); z = np.arange(L); best = (1e18, 0.0)
    for dz in GRID:
        Bs = np.interp(z - dz, z, Bp); e = float(((P - Bs)[LL] ** 2).sum())
        if e < best[0]: best = (e, float(dz))
    k = float((P - Bp)[LL].mean()); eo = float(((P - Bp - k)[LL] ** 2).sum()); return best[1], best[0], eo
def work(win):
    items = [it for it in IT if it['win'] == win]
    sv = np.load(f'{D}/{win}/sv.npy').astype(np.float32); t = np.load(f'{D}/{win}/truth.npy'); pap = np.load(f'{D}/{win}/pap.npy').astype(bool)
    H, W = t.shape; near = ndi.distance_transform_edt(~(t >= 64)) < 8; blank = (t <= 64) & ~near & pap; Bw = bg(sv, blank); res = []
    for it in items:
        z = np.load(f"{NPZ}/{it['name']}.npz"); m = z['mask']; y0, x0 = int(z['y0']), int(z['x0']); h, w = m.shape
        P = sv[:, y0:y0 + h, x0:x0 + w][:, m].mean(1); Bp = Bw[:, y0:y0 + h, x0:x0 + w][:, m].mean(1); dz, es, eo = shiftfit(P, Bp)
        rs = np.random.default_rng(zlib.crc32(('sf' + it['name']).encode())); my, mx = np.nonzero(m); nulls = []
        for _ in range(300):
            if len(nulls) >= NM: break
            dy, dx = int(rs.integers(0, H - h)), int(rs.integers(0, W - w)); mm = np.zeros((H, W), bool); mm[my + dy, mx + dx] = True
            if blank[mm].mean() < .95: continue
            ya, yb, xa, xb = max(0, dy - MG), min(H, dy + h + MG), max(0, dx - MG), min(W, dx + w + MG)
            ok = blank[ya:yb, xa:xb] & ~ndi.binary_dilation(mm[ya:yb, xa:xb], iterations=8); Bl = bg(sv[:, ya:yb, xa:xb], ok)
            mloc = mm[ya:yb, xa:xb]; Pn = sv[:, ya:yb, xa:xb][:, mloc].mean(1); Bn = Bl[:, mloc].mean(1); nulls.append(shiftfit(Pn, Bn)[0])
        res.append(dict(name=it['name'], win=win, st=it['strength'], tmed=it['tmed'], dz_obs=dz, sse_shift=es, sse_offset=eo, dz_null=nulls))
    print('done', win, len(res), flush=True); return res
_J = json.load(open(f"{B}/INDEX.json")); IT = _J["items"]; NPZ = _J.get("npz_dir", B)
if __name__ == '__main__':
    with Pool(NW) as Pp: R = [r for rr in Pp.map(work, sorted({it['win'] for it in IT})) for r in rr]
    S = {}
    for st in ('faint', 'mid', 'strong'):
        rr = [r for r in R if r['st'] == st and r['dz_null']]
        d = np.array([r['dz_obs'] - np.mean(r['dz_null']) for r in rr]); wins = sorted({r['win'] for r in rr})
        wm = np.array([np.mean([x for x, r in zip(d, rr) if r['win'] == w]) for w in wins])
        S[st] = dict(n=len(rr), n_windows=len(wins), dz_obs_median=float(np.median([r['dz_obs'] for r in rr])),
                     dz_null_median=float(np.median([x for r in rr for x in r['dz_null']])), excess_mean=float(d.mean()),
                     excess_t_window_clustered=float(wm.mean() / (wm.std(ddof=1) / np.sqrt(len(wm)))) if len(wm) > 2 else None,
                     frac_shift_beats_offset=float(np.mean([r['sse_shift'] < r['sse_offset'] for r in rr])))
    print(json.dumps(S, indent=1)); json.dump(dict(doc=__doc__, summary=S, items=R), open(O, 'w'))

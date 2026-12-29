"""the painter lab bank null + significance filter (the lead 22:2x). For every bank component c (the painter lab cbank, whole ink components of D1 TRAIN windows):
OBSERVED: residual R (cbank estimator: D1 sigma-12 normalised convolution of teacher-blank px, sigma-36 fallback in cores) on c's ink mask.
NULL: c's mask MOVED onto teacher-blank papyrus of the same window (>= 95 % of the moved mask blank, >= 90 % of its 12-px ring blank; up to
  NM placements, seeded), with the moved mask excluded from the blank set exactly like real ink; the same estimator on a local crop (margin 120 px,
  > 3 sigma of the sigma-36 fallback), giving the null residual on the moved mask.
Measures (same code for observed and null):
  band = argmax over layers of the mask-mean residual: near 9..18 / deep >= 22 or <= 5 / other;
  split-half: mask px split by a seeded checkerboard of 8-px blocks (spatial halves); band of half A vs half B, agreement (same band);
  s = mean residual over layers 12..18 (this sheet's recto zone) on the mask, one-sided (ink is brighter: near profiles are positive there).
Per component: z = (s_obs - mean(s_null)) / sd(s_null), p = 1 - Phi(z) (also empirical rank); BH FDR q = .10 over all components.
Outputs OUT.json: per component {name, st, band_obs, bands_null, s_obs, s_null, z, p, q_pass, split agreement obs / null}; summary printed:
band distribution obs vs null per strength (EXCESS), split-half agreement obs vs null, survivors per strength x band.
"""
import sys, os, json, zlib, numpy as np, cv2
from scipy import ndimage as ndi
from scipy.stats import norm
from multiprocessing import Pool
B, D, O = sys.argv[1:4]; NM = int(sys.argv[4]) if len(sys.argv) > 4 else 8; NW = int(sys.argv[5]) if len(sys.argv) > 5 else 6
MG = 120
def bg(sv, ok):
    out = []
    for s in (12.0, 36.0):
        w = cv2.GaussianBlur(ok.astype(np.float32), (0, 0), s); Bv = np.empty(sv.shape, np.float32)
        for l in range(sv.shape[0]): Bv[l] = cv2.GaussianBlur(sv[l] * ok, (0, 0), s) / np.maximum(w, 1e-3)
        out.append((Bv, w))
    (B12, w12), (B36, w36) = out; al = np.clip(w12 / .05, 0, 1)[None]; return al * B12 + (1 - al) * B36
def band(p):
    k = int(np.argmax(p)); return 'near' if 9 <= k <= 18 else ('deep' if (k >= 22 or k <= 5) else 'other')
def meas(R, m, halfA):
    pr = R[:, m].mean(1); a, b = m & halfA, m & ~halfA
    ba = band(R[:, a].mean(1)) if a.sum() > 20 else None; bb = band(R[:, b].mean(1)) if b.sum() > 20 else None
    return band(pr), float(pr[12:19].mean()), (ba == bb) if (ba and bb) else None
def work(win):
    items = [it for it in IT if it['win'] == win]
    sv = np.load(f'{D}/{win}/sv.npy').astype(np.float32); t = np.load(f'{D}/{win}/truth.npy'); pap = np.load(f'{D}/{win}/pap.npy').astype(bool)
    H, W = t.shape; near = ndi.distance_transform_edt(~(t >= 64)) < 8; blank = (t <= 64) & ~near & pap
    yy, xx = np.mgrid[0:H, 0:W]; half = ((yy // 8 + xx // 8) % 2 == 0)
    Robs = sv - bg(sv, blank); res = []
    for it in items:
        z = np.load(f"{B}/{it['name']}.npz"); m = z['mask']; y0, x0 = int(z['y0']), int(z['x0']); h, w = m.shape
        full = np.zeros((H, W), bool); full[y0:y0 + h, x0:x0 + w] = m
        b0, s0, ag0 = meas(Robs, full, half)
        rs = np.random.default_rng(zlib.crc32(it['name'].encode())); my, mx = np.nonzero(m); nulls = []
        for _ in range(400):
            if len(nulls) >= NM: break
            dy, dx = int(rs.integers(0, H - h)), int(rs.integers(0, W - w))
            mm = np.zeros((H, W), bool); mm[my + dy, mx + dx] = True
            if blank[mm].mean() < .95: continue
            ring = ndi.binary_dilation(mm[max(0, dy - 13):dy + h + 13, max(0, dx - 13):dx + w + 13], iterations=12)
            if blank[max(0, dy - 13):dy + h + 13, max(0, dx - 13):dx + w + 13][ring].mean() < .90: continue
            ya, yb, xa, xb = max(0, dy - MG), min(H, dy + h + MG), max(0, dx - MG), min(W, dx + w + MG)
            ok = blank[ya:yb, xa:xb] & ~ndi.binary_dilation(mm[ya:yb, xa:xb], iterations=8)
            Rl = sv[:, ya:yb, xa:xb] - bg(sv[:, ya:yb, xa:xb], ok)
            nulls.append(meas(Rl, mm[ya:yb, xa:xb], half[ya:yb, xa:xb]))
        res.append(dict(name=it['name'], st=it['strength'], npx=int(m.sum()), band_obs=b0, s_obs=s0, split_obs=ag0,
                        bands_null=[n[0] for n in nulls], s_null=[n[1] for n in nulls], split_null=[n[2] for n in nulls]))
    print('done', win, len(res), flush=True); return res
IT = json.load(open(f'{B}/INDEX.json'))['items']
if __name__ == '__main__':
    wins = sorted({it['win'] for it in IT})
    with Pool(NW) as P: R = [r for rr in P.map(work, wins) for r in rr]
    for r in R:
        sn = np.array(r['s_null']); r['z'] = float((r['s_obs'] - sn.mean()) / max(sn.std(ddof=1), 1e-6)) if len(sn) >= 4 else None
        r['p'] = float(1 - norm.cdf(r['z'])) if r['z'] is not None else None
    ps = [(r['p'], i) for i, r in enumerate(R) if r['p'] is not None]; ps.sort(); m = len(ps); thr = 0
    for k, (p, i) in enumerate(ps, 1):
        if p <= .10 * k / m: thr = k
    keep = {i for k, (p, i) in enumerate(ps, 1) if k <= thr}
    for i, r in enumerate(R): r['q_pass'] = i in keep
    from collections import Counter
    S = {}
    for st in ('faint', 'mid', 'strong'):
        rr = [r for r in R if r['st'] == st]; ob = Counter(r['band_obs'] for r in rr); nb = Counter(b for r in rr for b in r['bands_null'])
        no, nn = sum(ob.values()), sum(nb.values())
        so = [r['split_obs'] for r in rr if r['split_obs'] is not None]; sn = [x for r in rr for x in r['split_null'] if x is not None]
        S[st] = dict(n=no, obs={k: round(ob[k] / max(no, 1), 3) for k in ('near', 'deep', 'other')}, null={k: round(nb[k] / max(nn, 1), 3) for k in ('near', 'deep', 'other')},
                     split_agree_obs=round(float(np.mean(so)), 3) if so else None, split_agree_null=round(float(np.mean(sn)), 3) if sn else None,
                     survivors={k: sum(1 for r in rr if r['q_pass'] and r['band_obs'] == k) for k in ('near', 'deep', 'other')},
                     n_with_null=sum(1 for r in rr if r['z'] is not None))
    print(json.dumps(S, indent=1))
    json.dump(dict(doc=__doc__, summary=S, items=R), open(O, 'w'))

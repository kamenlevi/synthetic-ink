"""feas.py: MASKS ONLY (no CT value read). Do whole letters fit on 0211's bare host px under dv.py's own placing rules (dial P on)?
Host map per kit window = the paint pool's label 0: px.allow_of(T, P) minus dil((T >= 64) | ~P, 8) (train3p4f.strict). Outlines: public 0139 / 0814 donors (ITEMS3_0B crops of data/cgen5/pack; own piece = the T >= 128 component nearest the crop centre,
an approximation of the painter's K), drawn by version 2's side-A size classes and shape dials with loop_r2/dv.py's own functions.
Letter 1: whole K on label 0, 11 px inside a 160 px tile, E4 ring (11-20 px) >= 200 px label 0. Letter 2: another donor, same tile, whole K on label 0, 11 px away from letter 1, same ring rule."""
import sys, json, hashlib, numpy as np, cv2; cv2.setNumThreads(2); H = 'LABS/'; sys.path.insert(0, f'{H}/loop_r2'); import dv
F = 'LABS/first_painters/data'; D = f'{F}/teach/paris4/prep0211/pack0211_297W2'; rng = np.random.default_rng(int(sys.argv[2]) if len(sys.argv) > 2 else 1); N = int(sys.argv[1])
J = json.load(open(f'{D}/MANIFEST_V5.json')); S = json.load(open(f'{D}/STORES.json'))['stores']; t = np.load(f'{D}/t_0.npy', mmap_mode='r'); pp = np.load(f'{D}/pap_0.npy', mmap_mode='r'); K8 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)); OK = {}
for w in J['windows']:
    i = S[w['win']][1]; T = np.asarray(t[i]); P = np.unpackbits(pp[i], axis=-1).astype(bool); al = (T <= 64) & (cv2.distanceTransform((T < 64).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE) >= 8) & P; bd = cv2.dilate(((T >= 64) | ~P).astype(np.uint8), K8).astype(bool); ok = (al & ~bd)[:448, :448]; OK[w['win']] = (ok, int((T[:448, :448] == 0).sum()))
print('window: T = 0 px, label-0 px:', {k[-3:]: (n, int(o.sum())) for k, (o, n) in OK.items() if n}, flush=True); print('total T0', sum(n for _, n in OK.values()), 'label 0', sum(int(o.sum()) for o, _ in OK.values()))
g = f'{F}/cgen5/pack'; tp = np.load(f'{g}/t_0.npy', mmap_mode='r'); st = json.load(open(f'{g}/STORES.json'))['stores']; mw = [w for w in json.load(open(f'{g}/MANIFEST_V5.json'))['windows'] if w['fold'] == 0 and w['part'] == 'train']
I = np.load('DISK/prizes_renders/the painter lab/a3main/ink_0B/ITEMS3_0B.npz')['items']; L = []; ids = []
for r in I:
    w = mw[int(r[3])]; s_, i_ = st[w['win']]; T = np.load(f'{g}/t_{s_}.npy', mmap_mode='r') if s_ not in (0, '0') else tp; k = np.asarray(T[i_][int(r[4]):int(r[4]) + 160, int(r[5]):int(r[5]) + 160]) >= 128
    if k.shape != (160, 160) or not k.any(): L.append(np.zeros((160, 160), np.uint8)); ids.append(int(r[2])); continue
    nc, cc = cv2.connectedComponents(k.astype(np.uint8), connectivity=4); ys, xs = np.nonzero(k); j = np.argmin((ys - 80) ** 2 + (xs - 80) ** 2); L.append((cc == cc[ys[j], xs[j]]).astype(np.uint8)); ids.append(int(r[2]))
L = np.stack(L); ids = np.array(ids); MIN = 32; DL = json.load(open(f'{H}/loop_r2/dials/DIALS_A_r2parent.json'))['dials']; dd = dict(dv.OFF, **DL); ok_ = dv.usable(L, MIN); BI, BS = dv.bin_items(L, ok_, DL['SP'], ids); print('usable items', int(ok_.sum()), 'of', len(L), 'donor letters per class', [len(b) for b in BI], flush=True)
def shape(c):
    o = dv.draw_shape(rng, dd, L, lambda q: L[q] == 1, None, 0, MIN, BI[c]); return None if o is None else o[1]
def dist_ok(ok, K, y, x):          # E4 ring count at a window position
    p = 21; Kp = np.pad(K, p); d = cv2.distanceTransform((~Kp).astype(np.uint8), cv2.DIST_L2, 5); ring = (d >= 11) & (d <= 20); y0, x0 = y - p, x - p; h, w = Kp.shape; a, b = max(y0, 0), max(x0, 0); e, f = min(y0 + h, 448), min(x0 + w, 448); return int((ring[a - y0:e - y0, b - x0:f - x0] & ok[a:e, b:f]).sum()) >= 200
def spots(bad, K): r = cv2.matchTemplate(bad.astype(np.float32), K.astype(np.float32), cv2.TM_CCORR); return np.argwhere(r < .5)
W = [k for k, (o, n) in OK.items() if o.any()]; R = []; use = {k: 0 for k in W}
for n in range(N):
    ca, cb = rng.choice(len(BS), 2, p=BS); K = shape(ca); B = shape(cb)
    if K is None or B is None: continue
    pos = [(k, y, x) for k in W for y, x in spots(~OK[k][0], K)]; r = dict(ca=int(ca), cb=int(cb), area=int(K.sum()), n1=len(pos), ring=0, pair=0, tries=0)
    if pos:
        q = [pos[i] for i in rng.permutation(len(pos))[:40]]; good = [p for p in q if dist_ok(OK[p[0]][0], K, p[1], p[2])]; r['ring'] = len(good) / len(q)
        for (k, y, x) in good[:10]:
            r['tries'] += 1; ok = OK[k][0]; ty = int(np.clip(y - rng.integers(11, 160 - 11 - K.shape[0] + 1), 0, 288)); tx = int(np.clip(x - rng.integers(11, 160 - 11 - K.shape[1] + 1), 0, 288)); box = ok[ty:ty + 160, tx:tx + 160].copy(); m = np.zeros((160, 160), np.uint8); m[y - ty:y - ty + K.shape[0], x - tx:x - tx + K.shape[1]] = K
            far = cv2.distanceTransform(1 - m, cv2.DIST_L2, 5) >= 11; box &= far; box[:11] = 0; box[-11:] = 0; box[:, :11] = 0; box[:, -11:] = 0; s = spots(~box, B); s = [p for p in s[rng.permutation(len(s))[:10]] if dist_ok(ok, B, ty + p[0], tx + p[1])]
            if s: r['pair'] += 1; use[k] += 1
    R.append(r)
A = np.array([r['area'] for r in R]); n1 = np.array([r['n1'] for r in R]); print(f'{len(R)} letter pairs drawn; letter 1 fits somewhere: {np.mean(n1 > 0):.3f}; with the ring too: {np.mean([r["ring"] > 0 for r in R]):.3f}; a pair fits in at least one of up to 10 tries: {np.mean([r["pair"] > 0 for r in R]):.3f}')
print('median outline area all / fits / pair fits', np.median(A), np.median(A[n1 > 0]) if (n1 > 0).any() else None, np.median([r['area'] for r in R if r['pair']]) if any(r['pair'] for r in R) else None)
for c in range(len(BS)): q = [r for r in R if r['ca'] == c]; print('class', c, 'n', len(q), 'fits', round(float(np.mean([r['n1'] > 0 for r in q])), 2), 'pair', round(float(np.mean([r['pair'] > 0 for r in q])), 2)) if q else None
print('pairs by window', {k[-3:]: v for k, v in use.items() if v})

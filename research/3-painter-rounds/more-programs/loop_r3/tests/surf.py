"""surf.py: PF0_SURFACE.md. The painter's own e4 (train3arms15) on bare 0211 host px, and with the gap side fixed; control on kit_P4A. Prints shares only."""
import sys, os, json, hashlib, numpy as np, cv2; cv2.setNumThreads(2)
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'): os.environ[v] = '2'
F = 'LABS/first_painters/'; os.environ.setdefault('LE_DIALS', f'{F}/data/teach/dials'); sys.path.insert(0, f'{F}/code/proxy4/next'); a_ = sys.argv; sys.argv = a_[:1]; import train3arms15 as X; sys.argv = a_
SIG = X.SIG; ZZ = np.arange(17, dtype=np.float32)
def hfix(B):
    hs = np.stack([cv2.GaussianBlur(np.asarray(x, np.float32), (0, 0), SIG) for x in B]); G = np.clip(-np.diff(hs, axis=0), 0, None); G = G * (G >= np.partition(G, -3, axis=0)[-3]); z = (G * (ZZ[:-1, None, None] + .5)).sum(0) / G.sum(0).clip(1e-6); return cv2.GaussianBlur(z.astype(np.float32), (0, 0), SIG)
def flipped(B): hs = np.stack([np.asarray(x, np.float32) for x in B]); return bool(hs[:3].mean() < hs[-3:].mean())
K8 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)); Y, Xg = np.mgrid[:35, :35]; disk = ((Y - 17) ** 2 + (Xg - 17) ** 2 <= 17 ** 2)          # a disk of the painter's median letter area (~900 px)
def one(d, names, n, ref, half=None, want=3000):
    st = json.load(open(f'{d}/STORES.json'))['stores']; rng = np.random.default_rng(3); out = {}
    for w in names:
        s_, i = st[w]; sv = np.load(f'{d}/sv_{s_}.npy', mmap_mode='r')[i]; T = np.asarray(np.load(f'{d}/t_{s_}.npy', mmap_mode='r')[i]); P = np.unpackbits(np.load(f'{d}/pap_{s_}.npy', mmap_mode='r')[i], axis=-1).astype(bool); N = half or T.shape[0]; sv = np.asarray(sv[:, :N, :N]); T, P = T[:N, :N], P[:N, :N]
        ok = (T <= 64) & (cv2.distanceTransform((T < 64).astype(np.uint8), cv2.DIST_L2, 5) >= 8) & P & ~cv2.dilate(((T >= 64) | ~P).astype(np.uint8), K8).astype(bool)
        if ok.sum() < 900: continue
        r = cv2.matchTemplate((~ok).astype(np.float32), disk.astype(np.float32), cv2.TM_CCORR); q = np.argwhere(r < .5)
        if not len(q): continue
        R = []; kf = X.height
        for y, x in q[rng.permutation(len(q))[:n]]:
            p = (int(y), int(x)); X.height = kf; e = X.e4(sv, ok, p, disk); X.height = hfix; g = X.e4(sv, ok, p, disk); X.height = kf
            if e is None: continue
            cy, cx = p[0] + 17, p[1] + 17; ty, tx = int(np.clip(cy - 80, 0, N - 160)), int(np.clip(cx - 80, 0, N - 160)); R.append((e, g, flipped(sv[:, ty:ty + 160, tx:tx + 160])))
        if R: A = np.array(R, float); out[w] = A; print(w, len(A), 'spots; painter E4 median', round(float(np.median(A[:, 0])), 2), '| side fixed', round(float(np.median(A[:, 1])), 2), '| other side taken in', round(float(A[:, 2].mean()), 2), '| share within 1.5:', round(float((abs(A[:, 0] - ref) <= 1.5).mean()), 2), 'fixed', round(float((abs(A[:, 1] - ref) <= 1.5).mean()), 2), flush=True)
    A = np.concatenate(list(out.values())); m = lambda c: np.mean([(abs(v[:, c] - ref) <= 1.5).mean() for v in out.values()]); print('ALL', len(out), 'windows, mean over windows: painter', round(float(m(0)), 3), 'side fixed', round(float(m(1)), 3), 'other side taken', round(float(np.mean([v[:, 2].mean() for v in out.values()])), 3))
print('height SIG', SIG); d = f'{F}/data/teach/paris4/prep0211/pack0211_297W2'; hashlib.md5(open(f'{d}/MANIFEST_V5.json', 'rb').read()).hexdigest() == '3c381af7605c818d2448e9abebae2ff5' or sys.exit('pack')
print('--- 0211'); one(d, sorted(json.load(open(f'{d}/STORES.json'))['stores']), 200, 8.15, 448)
k = f'{F}/data/teach/paris4/kits/kit_P4A'; nm = sorted(json.load(open(f'{k}/STORES.json'))['stores']); print('--- Paris 4 control (kit_P4A, every 9th window)'); one(k, nm[::9], 40, 8.40)

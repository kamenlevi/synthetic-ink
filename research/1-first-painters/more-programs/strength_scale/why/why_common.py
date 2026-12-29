"""lab why shared helpers: bank loading (read-only memmaps), normalisation as the reader sees it, AUC per crop, place split, place bootstrap.
Report-only. Inputs and their md5s: INPUTS.txt / INPUTS_MD5.txt. Writes nothing itself."""
import hashlib, json, os
import numpy as np
BANK = os.environ.get('WHY_BANK', 'LABS/LAB_SIM2_0211/out')
UNIT = 'LABS/first_painters/data/teach/dials/unit.npy'; UNIT_MD5 = 'e86df84be059ccf3b7feed08273bd655'
SCROLL = {'0B': 'PHerc0139', '1B': 'PHerc0814'}
NB = 2000


def md5f(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()


def q0(check=True):
    """the painter lab's depth weights, unit length (diag_ct.lean(unit.npy)[0])"""
    if check: assert md5f(UNIT) == UNIT_MD5, 'unit.npy changed'
    w = np.load(UNIT).astype(float); return (w / np.sqrt((w ** 2).sum())).astype(np.float32)


class Bank:
    """one cell's crops, memory-mapped read-only; X* raw uint8 (n,17,128,128) except X_BL (float16, already normalised + augmented as a batch gets it)"""
    def __init__(s, cell, root=None):
        d = f'{root or BANK}/bank_{cell}'; s.d, s.cell = d, cell
        ld = lambda n: np.load(f'{d}/{n}.npy', mmap_mode='r')
        s.X0, s.XH, s.XL, s.Y = ld('X0'), ld('X_H'), ld('X_L'), ld('Y'); m = np.load(f'{d}/meta1.npz'); s.st, s.place, s.win = m['st'].astype(np.float32), m['place'].astype(str), m['win'].astype(str)
        s.XBL, s.YBL = ld('X_BL'), ld('YBL'); s.placeBL = np.load(f'{d}/metaBL.npz')['place'].astype(str)
        s.XR, s.YR = ld('X_R'), ld('YR'); r = np.load(f'{d}/metaR.npz'); s.stR, s.placeR = r['st'].astype(np.float32), r['place'].astype(str)
        s.n = len(s.X0)

    def norm(s, X, i, st=None):
        """(raw - window median) / window IQR, float32, as px.norm_stats + the cutter's g()"""
        m, q = (st if st is not None else s.st)[i]; return (np.asarray(X[i], np.float32) - m) / q


def auc(score, y):
    """AUC of label 1 against label 0 (255 ignored); nan if a class is empty"""
    s = np.asarray(score, np.float64).ravel(); y = np.asarray(y).ravel(); a, b = s[y == 1], s[y == 0]
    if len(a) == 0 or len(b) == 0: return np.nan
    from scipy.stats import rankdata
    r = rankdata(np.concatenate([a, b])); return float((r[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b)))


def place_split(places, seed=7171):
    """2 parts of the cell's places (seeded); -> part index per crop (0 / 1)"""
    u = np.array(sorted(set(places))); r = np.random.default_rng(seed).permutation(len(u)); half = set(u[r[: len(u) // 2]]); return np.array([0 if p in half else 1 for p in places])


def boot(vals, places, nb=NB, seed=11, stat=np.nanmean):
    """point + 95 % range of a per-crop statistic, places redrawn (crop-weighted mean of the drawn places' crops)"""
    v = np.asarray(vals, float); p = np.asarray(places); ok = np.isfinite(v); v, p = v[ok], p[ok]; u, g = np.unique(p, return_inverse=True); k = len(u)
    s, c = np.bincount(g, v, k), np.bincount(g, None, k); r = np.random.default_rng(seed); W = np.stack([np.bincount(r.integers(0, k, k), minlength=k) for _ in range(nb)])
    b = (W @ s) / np.maximum(W @ c, 1); return [float(v.mean()), *map(float, np.percentile(b, [2.5, 97.5]))], k


def boot_diff(v1, p1, v2, p2, nb=NB, seed=12):
    """difference of two cells' crop-weighted means, each cell's places redrawn on its own"""
    out = []
    for v, p, sd in ((v1, p1, seed), (v2, p2, seed + 1)):
        v = np.asarray(v, float); p = np.asarray(p); ok = np.isfinite(v); v, p = v[ok], p[ok]; u, g = np.unique(p, return_inverse=True); k = len(u); s, c = np.bincount(g, v, k), np.bincount(g, None, k)
        r = np.random.default_rng(sd); W = np.stack([np.bincount(r.integers(0, k, k), minlength=k) for _ in range(nb)]); out.append(((W @ s) / np.maximum(W @ c, 1), float(v.mean())))
    d = out[0][0] - out[1][0]; return [out[0][1] - out[1][1], *map(float, np.percentile(d, [2.5, 97.5]))]


def boot_ratio(v1, p1, v2, p2, nb=NB, seed=13, stat='median'):
    """ratio cell1 / cell2 of a per-crop statistic's median (or mean), places redrawn in each cell"""
    f = np.nanmedian if stat == 'median' else np.nanmean; out = []
    for v, p, sd in ((v1, p1, seed), (v2, p2, seed + 1)):
        v = np.asarray(v, float); p = np.asarray(p); u, g = np.unique(p, return_inverse=True); k = len(u); r = np.random.default_rng(sd); idx = [np.flatnonzero(g == j) for j in range(k)]
        bs = np.array([f(v[np.concatenate([idx[j] for j in r.integers(0, k, k)])]) for _ in range(nb)]); out.append((bs, float(f(v))))
    q = out[0][0] / out[1][0]; return [out[0][1] / out[1][1], *map(float, np.percentile(q, [2.5, 97.5]))]


def fmt(z):
    if max(abs(z[0]), abs(z[1]), abs(z[2])) < .01 and z[0] != 0: return f'{z[0]:+.3e} [{z[1]:+.3e}, {z[2]:+.3e}]'
    return f'{z[0]:+.3f} [{z[1]:+.3f}, {z[2]:+.3f}]'
fmtr = lambda z: f'{z[0]:.3f} [{z[1]:.3f}, {z[2]:.3f}]'

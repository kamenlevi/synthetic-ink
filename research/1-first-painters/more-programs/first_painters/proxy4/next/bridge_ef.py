"""
tx2.geom / okring / estimate (read, not run): canvas = outline k at p + 28 px; d = L2 distance from k; ring = 6 <= d <= 20 px and ok; ok = papyrus, teacher label < 64 and
>= 8 px from any teacher ink (t >= 64); the profile = the ring's mean over each of the 17 layers; s = surface(profile): smoothed over layers (Gaussian sigma 1), the layer step
of steepest |rise| (clipped to 1 .. 14), sub-layer by a parabola, + .5.
Check: on TPLANT's 200 hosts (TP_ITEMS fa549180; outlines from EF_PROPS.npz K by their q, read by a numpy-only unpickler), the re-implemented s against the stored s:
share with the same rounded layer (needed >= 95 %), and max |difference|. No image, no CT values printed.
"""
import sys, os, io, json, zipfile, pickle, hashlib, numpy as np, cv2
from scipy import ndimage as ndi
FA = 'LABS/first_painters/'; LB = 'LABS/'; PACK = f'{FA}/data/cgen5/pack'
TPI, TPI_MD5 = f'{LB}/tplant/out/TP_ITEMS.npz', 'fa549180407440db1e968c5bf618d5d0'; EFP = f'{LB}/efree/out/EF_PROPS.npz'
md5f = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest(); md5f(TPI) == TPI_MD5 or sys.exit('REFUSED: TP_ITEMS is not fa549180')
RIN, RING, MARG = 5, (6, 20), 28
def surface(prof):
    v = ndi.gaussian_filter1d(np.asarray(prof, float), 1.0); g = np.diff(v); k = int(np.clip(np.argmax(np.abs(g)), 1, len(g) - 2)); a, b, c = g[k - 1:k + 2]; den = a - 2 * b + c
    return k + .5 + (.5 * (a - c) / den if abs(den) > 1e-9 else 0.)
def okmask(t, pap):
    ink = t >= 64; return (cv2.distanceTransform((~ink).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE) >= 8) & pap.astype(bool) & (t < 64)
def s_ef(V, ok, p, k):
    H = V.shape[1]; y0, x0 = max(0, p[0] - MARG), max(0, p[1] - MARG); y1, x1 = min(H, p[0] + k.shape[0] + MARG), min(H, p[1] + k.shape[1] + MARG); Kc = np.zeros((y1 - y0, x1 - x0), bool)
    Kc[p[0] - y0:p[0] - y0 + k.shape[0], p[1] - x0:p[1] - x0 + k.shape[1]] = k; d = cv2.distanceTransform((~Kc).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    ring = (d >= RING[0]) & (d <= RING[1]) & ok[y0:y1, x0:x1]; Vc = np.asarray(V[:, y0:y1, x0:x1], np.float64); return surface(Vc[:, ring].mean(1)), int(ring.sum())
class NumpyOnly(pickle.Unpickler):
    OK = {('numpy.core.multiarray', '_reconstruct'), ('numpy._core.multiarray', '_reconstruct'), ('numpy', 'ndarray'), ('numpy', 'dtype'), ('numpy.core.multiarray', 'scalar'), ('numpy._core.multiarray', 'scalar')}
    def find_class(self, mod, name):
        if (mod, name) in self.OK: return super().find_class(mod, name)
        raise pickle.UnpicklingError(f'refused: {mod}.{name}')
def obj(f_, key):
    with zipfile.ZipFile(f_) as z, z.open(f'{key}.npy') as f:
        b = io.BytesIO(f.read()); v = np.lib.format.read_magic(b); hdr = (np.lib.format.read_array_header_1_0 if v == (1, 0) else np.lib.format.read_array_header_2_0)(b); hdr[2] == np.dtype(object) or sys.exit(f'{key} is not an object array')
        return NumpyOnly(b).load()
if __name__ == '__main__':
    Z = np.load(TPI, allow_pickle=False); q, hw, at, s_st = Z['q'].astype(int), Z['hw'].astype(int), Z['at'].astype(int), Z['s'].astype(float); n = len(q)
    E = np.load(EFP, allow_pickle=False); ks = E['kshape']; KB = obj(EFP, 'K'); K = lambda i: np.unpackbits(np.asarray(KB[i], np.uint8))[:int(np.prod(ks[i]))].reshape(ks[i]).astype(bool)
    import importlib.util; sp = importlib.util.spec_from_file_location('cg5', f'{FA}/code/frozen/cgen5/cg5.py'); cg5 = importlib.util.module_from_spec(sp); sp.loader.exec_module(cg5)
    P = cg5.Pack(PACK, 0, 'train'); OK = {}; s_re, nr = np.zeros(n), np.zeros(n, int)
    for i in range(n):
        w = int(hw[i]); OK.setdefault(w, okmask(np.asarray(P.t[w]), np.asarray(P.pap[w]))); s_re[i], nr[i] = s_ef(P.sv[w], OK[w], tuple(at[i]), K(int(q[i])))
    d = s_re - s_st; same = float(np.mean(np.array([round(x) for x in s_re]) == np.array([round(x) for x in s_st])))
    print(f'EDIT-FREE RULE RE-IMPLEMENTED on {n} TPLANT hosts: same rounded layer as the stored s on {same:.1%} (needed >= 95 %); |re - stored| max {np.abs(d).max():.2e}, mean {np.abs(d).mean():.2e}; exact (< 1e-9) on {np.mean(np.abs(d) < 1e-9):.1%}; ring px min {nr.min()}')
    print('->', 'PASS' if same >= .95 else 'FAIL')
    json.dump(dict(code=md5f(os.path.abspath(__file__)), tp_items=TPI_MD5, ef_props=md5f(EFP), n=n, same=same, maxdiff=float(np.abs(d).max()), passed=bool(same >= .95)), open(sys.argv[1], 'w'), indent=1)

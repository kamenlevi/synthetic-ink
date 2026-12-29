"""
plain arrays by np.load without pickle; the per-host region rows / cols ry, rx by a restricted unpickler that rebuilds numpy arrays only and runs no other code).
For each host: EDIT-FREE's s (TP_ITEMS 's', E.surface of the ring's mean profile, as stored) against MR's s = the mean over the host region of train3arms2.height() on the same
bare CT (window hw of the fold-0 TRAIN pack, as tplant.py, crop = region box + 32 px, clipped to the window). Prints the mean and spread of (MR s - EDIT-FREE s), its 95 % interval with host PLACES
resampled (seed 9491, 20,000 draws), and the share of hosts where np.rint(MR s) == round(EDIT-FREE s). PASS only if |mean| < .25 layer AND the share >= .80. No image, no CT values printed.
"""
import sys, os, io, json, zipfile, pickle, hashlib, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import train3arms2 as Q2
FA = 'LABS/first_painters/'; TPI, TPI_MD5 = 'LABS/tplant/out/TP_ITEMS.npz', 'fa549180407440db1e968c5bf618d5d0'; PACK = f'{FA}/data/cgen5/pack'
md5f = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
md5f(TPI) == TPI_MD5 or sys.exit('REFUSED: TP_ITEMS is not fa549180'); md5f(Q2.__file__) == '65507e8909091f4f5cc9c97f92e578c6' or sys.exit('not train3arms2 65507e89')
class NumpyOnly(pickle.Unpickler):
    OK = {('numpy.core.multiarray', '_reconstruct'), ('numpy._core.multiarray', '_reconstruct'), ('numpy', 'ndarray'), ('numpy', 'dtype'), ('numpy.core.multiarray', 'scalar'), ('numpy._core.multiarray', 'scalar')}
    def find_class(self, mod, name):
        if (mod, name) in self.OK: return super().find_class(mod, name)
        raise pickle.UnpicklingError(f'refused: {mod}.{name}')
def obj(key):
    """an object array from the npz, numpy arrays only"""
    with zipfile.ZipFile(TPI) as z, z.open(f'{key}.npy') as f:
        b = io.BytesIO(f.read()); v = np.lib.format.read_magic(b); hdr = (np.lib.format.read_array_header_1_0 if v == (1, 0) else np.lib.format.read_array_header_2_0)(b); hdr[2] == np.dtype(object) or sys.exit(f'{key} is not an object array')
        return NumpyOnly(b).load()
Z = np.load(TPI, allow_pickle=False); s_ef, hw, hplace = np.asarray(Z['s'], float), np.asarray(Z['hw'], int), [str(x) for x in Z['hplace']]; RY, RX = obj('ry'), obj('rx'); n = len(s_ef)
len(RY) == len(RX) == n or sys.exit('ry / rx do not match the hosts')
import importlib.util; sp = importlib.util.spec_from_file_location('cg5', f'{FA}/code/frozen/cgen5/cg5.py'); cg5 = importlib.util.module_from_spec(sp); sp.loader.exec_module(cg5)
P = cg5.Pack(PACK, 0, 'train'); H = P.H; s_h = np.zeros(n)
for i in range(n):
    ry, rx = np.asarray(RY[i], int), np.asarray(RX[i], int); y0, y1, x0, x1 = max(0, ry.min() - 32), min(H, ry.max() + 33), max(0, rx.min() - 32), min(H, rx.max() + 33)
    B = np.asarray(P.sv[hw[i]][:, y0:y1, x0:x1]); h = Q2.height(B); s_h[i] = float(h[ry - y0, rx - x0].mean())
d = s_h - s_ef; agree = float(np.mean(np.rint(s_h) == np.array([round(x) for x in s_ef]))); pls = sorted(set(hplace)); gi = {p: np.flatnonzero(np.array(hplace) == p) for p in pls}
rng = np.random.default_rng(9491); bm = np.array([np.mean(np.concatenate([d[gi[p]] for p in rng.choice(pls, len(pls))])) for _ in range(20000)]); lo, hi = np.percentile(bm, [2.5, 97.5])
ok = abs(d.mean()) < .25 and agree >= .80
print(f'SURFACE BRIDGE ((149) 2): {n} TPLANT hosts on {len(pls)} host places; MR s (height() mean over the region) - EDIT-FREE s: mean {d.mean():+.4f} layer, sd {d.std():.4f}, median {np.median(d):+.4f}, 10-90 % {np.percentile(d, 10):+.3f} .. {np.percentile(d, 90):+.3f}; 95 % (places resampled) [{lo:+.4f}, {hi:+.4f}]')
print(f'same rounded layer on {agree:.1%} of hosts; |diff| > .5 on {np.mean(np.abs(d) > .5):.1%}, > 1 on {np.mean(np.abs(d) > 1):.1%}')
print(f'-> {"PASS: MR stands with height()" if ok else "FAIL: MR is placed with EDIT-FREE rule re-implemented (same rounded layer on >= 95 % of TPLANT hosts)"} (|mean| < .25: {abs(d.mean()) < .25}; agree >= 80 %: {agree >= .80})')
json.dump(dict(code=md5f(os.path.abspath(__file__)), tp_items=TPI_MD5, n=n, places=len(pls), mean=float(d.mean()), sd=float(d.std()), ci=[float(lo), float(hi)], agree=agree, passed=bool(ok)), open(sys.argv[1], 'w'), indent=1)

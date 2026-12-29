"""ground.py (lab letters, the test page + A1): endless made-up MAPS of a reader for the letter part. Cells of 8 px, 128 x 128 = one window of 1 cm. Never papyrus, never 0211.
pages N SEED    N pages of script0211's generator (code/gen.py, unchanged) -> out/lp/PAGES_<SEED>.npz (share of ink a cell, letter number a cell)
KINDS: 1 lines of writing | 0 bare | 2 the same letters thrown about | 4 creases and clumps. Strokes of kinds 1 and 2 are ink; only kind 1 is 'lines'."""
import os, sys, glob, time; os.environ.setdefault('OMP_NUM_THREADS', '1'); sys.dont_write_bytecode = True
import numpy as np, cv2; from scipy import ndimage as ndi; cv2.setNumThreads(1)
ME = 'LABS/letters'; N = 128; sys.path.insert(0, f'{ME}/code')
def pages(n, seed):
    sys.path.insert(0, 'LABS/script0211/code'); import gen; r = np.random.default_rng(seed); X, I, t = [], [], time.process_time()
    for _ in range(n): M, ID, *_ = gen.page(r); X.append(cv2.resize(M.astype(np.float32) * 255, (256, 256), interpolation=cv2.INTER_AREA).round().astype(np.uint8)); I.append(ndi.maximum_filter(ID, 8)[4::8, 4::8].astype(np.uint16))
    np.savez_compressed(f'{ME}/out/lp/PAGES_{seed}.npz', X=np.array(X), I=np.array(I)); print('PART DONE pages', seed, n, 'ink share', round(float(np.mean(X) / 255), 3), 'processor s', round(time.process_time() - t))
class Ink:
    """pages (each fifth held back) and real Paris 4 outlines (maker.py's bank: its own held-back part)"""
    def __init__(s, part):
        import maker as K; f = sorted(glob.glob(f'{ME}/out/lp/PAGES_*.npz')); X, I = (np.concatenate([np.load(g)[k] for g in f]) for k in 'XI'); k = (np.arange(len(X)) % 5 == 0) == (part == 'check'); s.X, s.I, s.B, s.other = X[k], I[k], K.Bank(part).X, K.other
    def draw(s, r):
        """-> (ink share, letter number) on a field of about 256 cells"""
        if r.random() < .7: j = r.integers(len(s.X)); return s.X[j].astype(np.float32) / 255, s.I[j].astype(np.int32)
        b = cv2.resize(s.B[r.integers(len(s.B))], (248, 248), interpolation=cv2.INTER_CUBIC).astype(np.float32) / 255; l, _ = ndi.label(b > .3, np.ones((3, 3))); return np.clip(b, 0, 1), ndi.grey_dilation(l, size=3)
def thrown(b, l, r):
    o, q = np.zeros_like(b), np.zeros_like(l); H, W = b.shape
    for i, sl in enumerate(ndi.find_objects(l), 1):
        if sl is None: continue
        m = l[sl] == i; h, w = m.shape; y, x = r.integers(0, H - h + 1), r.integers(0, W - w + 1); m = np.where(m, b[sl], 0); k = m > o[y:y + h, x:x + w]; o[y:y + h, x:x + w][k] = m[k]; q[y:y + h, x:x + w][k] = i
    return o, q
def field(r, n, ell): k = int(np.ceil(n / ell)) + 3; g = cv2.resize(r.normal(size=(k, k)).astype(np.float32), None, fx=ell, fy=ell, interpolation=cv2.INTER_CUBIC); return g[:n, :n]
def lay(b, light, r):
    """a turned, stretched cut-out of N x N cells; the same for ink and light"""
    z = np.exp(r.normal(0, .15)); sx = z * np.exp(r.normal(0, .07)); a = np.radians(r.normal(0, 3)); H = b.shape[0]; R = np.array([[np.cos(a) * sx, -np.sin(a) * z, 0], [np.sin(a) * sx, np.cos(a) * z, 0]]); c = np.array([r.uniform(*sorted((min(N / 2 / q, H / 2), max(H - N / 2 / q, H / 2)))) for q in (sx, z)]); R[:, 2] = N / 2 - R[:, :2] @ c; return [cv2.warpAffine(q, R, (N, N), flags=cv2.INTER_LINEAR) for q in (b, light)]
def norm(z, ok): a, m, b = np.percentile(z[ok], [25, 50, 75]); return np.where(ok, np.clip((z - m) / max(b - a, .05), -4, 8), 0).astype(np.float32)
def fill(z): ok = np.isfinite(z); return np.where(ok, z, np.median(z[ok])).astype(np.float32), ok
class Bare:
    """the eye's answers to papyrus read the wrong way round; each fifth window held back. near = cells round real ink the maps may still show: unknown"""
    def __init__(s, part, near=5):
        s.W = []
        for f in sorted(glob.glob(f'{ME}/out/lp/EYES_?_4.npz')):
            z = np.load(f)
            for k in sorted(int(q[1:]) for q in z.files if q[0] == 'z'):
                if (k % 5 == 0) == (part == 'check'):
                    v = z[f'z{k}'].astype(np.float32)
                    if np.isfinite(v).mean() > .4: s.W.append((*fill(v), cv2.dilate((z[f'i{k}'] > 25).astype(np.uint8), np.ones((2 * near + 1,) * 2)) > 0 if near else z[f'i{k}'] > 255, k))
    def draw(s, r): z, ok, u, _ = s.W[r.integers(len(s.W))]; f = [(-1, 1), (1, -1), (-1, -1)][r.integers(3)]; f = tuple(slice(None, None, v) for v in f); return z[f], ok[f], u[f]          # never upright: what the maps still show of real writing (known ink .595 above bare) then never stands as writing does; the made writing itself is never flipped (the judge 14:11)
def make(ink, bare, r, kind=None, strength=None):
    """-> map, papyrus, target (0 bare, 1 ink, 2 unknown), lines, strength, kind"""
    kind = int(r.choice([1, 0, 2, 4], p=[.5, .2, .18, .12])) if kind is None else kind; z, ok, u = bare.draw(r); z = cv2.GaussianBlur(z, (0, 0), r.uniform(.35, .9)) if r.random() < .5 else z; s = float(strength or np.exp(r.uniform(np.log(.3), np.log(6)))); y = np.zeros((N, N), np.uint8); q = max(np.subtract(*np.percentile(z[ok], (75, 25))), .05)
    if kind == 4: t = cv2.resize(ink.other(r), (N, N), interpolation=cv2.INTER_LINEAR); z = z + q * s * cv2.GaussianBlur(t, (0, 0), r.uniform(.8, 3))
    elif kind:
        b, l = ink.draw(r); b, l = thrown(b, l, r) if kind == 2 else (b, l); k = np.exp(r.uniform(np.log(.4), np.log(6))); n = int(l.max()) + 1; g = r.gamma(k, 1 / k, n).astype(np.float32) * (r.random(n) < r.choice([1, .85, .6])); g[0] = 0; amp = r.uniform(0, 1.2); light = g[l] * np.exp(amp * field(r, len(b), r.uniform(6, 30)) - amp ** 2 / 2); b, light = lay(b, light, r); t = b * light; z = z + q * s * cv2.GaussianBlur(t, (0, 0), np.exp(r.uniform(np.log(.7), np.log(3)))); y[b > .1] = 2; y[(b > .5) & (light > .2)] = 1
    y[(y == 0) & u] = 2; y[~ok] = 2; return norm(z, ok), ok, y, int(kind == 1), s if kind else 0., kind
if __name__ == '__main__' and sys.argv[1] == 'pages': pages(int(sys.argv[2]), int(sys.argv[3]))

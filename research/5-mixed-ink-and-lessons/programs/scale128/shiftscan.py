"""shiftscan.py (lab scale128): do the letter labels lie on the ink? Reader-free and without a named shift: every shift from -32 to +32 px in both directions at once, by cross-correlation.
For each window: brightness of a band of layers minus its surroundings (Gauss 15 px, papyrus only); then letter px minus the ring of 24 px around them, for the label moved by every (dy, dx). Positive = the ink lies dy px UP and dx px LEFT of the label (lab firstink's sign).
Windows: only those today's readers and REAL1 may train on (cell 0B's training list) and side B of Paris 4 (folder kit_P4B). No test half, no set A, no 0211, no score of any reader.
  test | run"""
import sys, os, json; os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np, cv2; cv2.setNumThreads(1); from scipy import fft
F = 'LABS/first_painters/'; PK = {'cgen5': f'{F}/data/cgen5/pack', 'P4B': f'{F}/data/teach/paris4/kits/kit_P4B'}; R, S = 32, 1120; BANDS = {'4-8': slice(4, 9), '8-12': slice(8, 13), '13-16': slice(13, 17)}
G = lambda a, s: cv2.GaussianBlur(a.astype(np.float32), (0, 0), s, borderType=cv2.BORDER_REFLECT)
def cross(A, B):
    """sum over px of a(p) b(p + d) for d in -R..R: how much of a lies under b when b is moved by d up and left"""
    c = fft.irfft2(np.conj(A) * B, s=(S, S)); i = np.arange(-R, R + 1) % S; return c[np.ix_(i, i)]
def window(V, T, P):
    """V (17,H,W), T label, P papyrus -> one contrast surface a band, in spreads of the papyrus"""
    t = (T >= 128) & P; ring = (cv2.dilate(t.astype(np.uint8), np.ones((49, 49), np.uint8)) > 0) & ~(T >= 64); m = P.astype(np.float32); t = T >= 128
    if (t & P).sum() < 500: return None
    n = np.maximum(G(m, 15), 1e-3); Ft, Fr, Fm = (fft.rfft2(q.astype(np.float32), s=(S, S)) for q in (t, ring, m)); nt, nr = cross(Fm, Ft), cross(Fm, Fr); o = []
    for b in BANDS.values():
        x = V[b].mean(0, dtype=np.float32); h = np.clip(x - G(x * m, 15) / n, -60, 60) * m; h -= m * h[P].mean(); sd = h[P].std(); Fh = fft.rfft2(h, s=(S, S)); o.append((cross(Fh, Ft) / np.maximum(nt, 1) - cross(Fh, Fr) / np.maximum(nr, 1)) / sd)
    return np.array(o, np.float32)
def peak(c, a=1):
    """top of the |contrast| surface, smoothed a little; a = sign"""
    q = G(a * c, 1.5); i, j = np.unravel_index(q.argmax(), q.shape); return int(i) - R, int(j) - R, float(c[i, j])
def report(rec, name):
    place = np.array([r[0] for r in rec]); C = np.array([r[1] for r in rec]); U = np.unique(place); M = np.array([C[place == u].mean(0) for u in U]); g = np.random.default_rng(893998); print(f'{name}: {len(rec)} windows, {len(U)} places; letter px minus the ring around them, in spreads of the papyrus')
    for j, b in enumerate(BANDS):
        c = M[:, j].mean(0); s = 1 if abs(c.max()) >= abs(c.min()) else -1; y, x, v = peak(c, s); boot = np.array([peak(M[g.integers(0, len(U), len(U)), j].mean(0), s)[:2] for _ in range(1000)]); q = lambda k: '[%d, %d]' % tuple(np.percentile(boot[:, k], [2.5, 97.5])); se = lambda dy, dx: M[:, j, R + dy, R + dx].std(ddof=1) / len(U) ** .5; d = M[:, j, R + y, R + x] - M[:, j, R, R]; print(f'   layers {b:5s} as it lies {c[R, R]:+.3f} (se {se(0, 0):.3f}) | top {v:+.3f} at {y:+d} up, {x:+d} left; 95 % up {q(0)}, left {q(1)} | at 8, 8: {c[R + 8, R + 8]:+.3f}, at -8, -8: {c[R - 8, R - 8]:+.3f}, at 8, -8: {c[R + 8, R - 8]:+.3f}, at -8, 8: {c[R - 8, R + 8]:+.3f} | top minus as it lies {d.mean():+.3f} (se {d.std(ddof=1) / len(U) ** .5:.3f})', flush=True)
def cmd_run():
    sp = json.load(open(f'{F}/data/proxy4/SPLIT3.json')); tr = set(sp['cells']['0B']['train']); te = set(sp['cells']['0B']['test']); assert not tr & te; out = {}
    for p, d in PK.items():
        st = json.load(open(f'{d}/STORES.json'))['stores']; V, T, P = (np.load(f'{d}/{k}_0.npy', mmap_mode='r') for k in ('sv', 't', 'pap'))
        for w in sorted(st):
            if p == 'cgen5' and w not in tr: continue
            i = st[w][1]; pap = np.unpackbits(np.asarray(P[i]), axis=-1).astype(bool); c = window(np.asarray(V[i]), np.asarray(T[i]), pap)
            if c is None: continue
            k = 'Paris 4, side B' if p == 'P4B' else w.split('_')[1]; out.setdefault(k, []).append(('_'.join(w.split('_')[:4]) if p == 'P4B' else str(sp['comp'].get(w, w)), c))
    for k in sorted(out): report(out[k], k)
def cmd_test():
    g = np.random.default_rng(1); ok = []; say = lambda t, c: (ok.append(bool(c)), print('PASS' if c else 'FAIL', t))
    for sh in ((0, 0), (8, 8), (-5, 11)):
        rec = []
        for w in range(12):
            ink = np.zeros((1024, 1024), np.uint8)
            for _ in range(20): y, x = g.integers(100, 860, 2); a, b = g.integers(20, 70, 2); ink[y:y + a, x:x + b] = 255
            P = np.ones((1024, 1024), bool); P[:, 900:] = False; bg = G(g.normal(0, 1, (1024, 1024)), 4); bg = bg / bg.std() * 12; V = np.repeat((120 + bg)[None], 17, 0); V[8:13] += 3 * (ink > 0); T = np.roll(ink, sh, (0, 1)); rec.append((w // 2, window(np.clip(V, 0, 255).astype(np.uint8), T, P)))
        c = np.mean([r[1][1] for r in rec], 0); y, x, v = peak(c); say(f'ink of a quarter spread, label moved by {sh}: the top is found at {(y, x)}', abs(y - sh[0]) <= 1 and abs(x - sh[1]) <= 1)
    c = np.mean([r[1][0] for r in rec], 0); say(f'layers without ink: nothing stands out ({c.max():+.3f} against {v:+.3f})', c.max() < .5 * v); print(f'{sum(ok)} of {len(ok)} PASS'); sys.exit(0 if all(ok) else 1)
if __name__ == '__main__': dict(test=cmd_test, run=cmd_run)[sys.argv[1]]()

"""dress.py (lab dress, 23 Dec 2026): DRESSED ink, the test rules's third kind: real strokes of a DONOR roll in the look of a HOST roll. NOTHING OF 0211 IS OPENED HERE.
IDEA: two rolls differ mostly in their PAPYRUS, and papyrus is measured on bare ground (cm2 of it, no stroke needed). So the map donor -> host is learned on BARE papyrus of both and laid over the donor's whole window, ink and bare alike: whatever ink adds to its own papyrus stays the donor's own.
THE MAP, linear, no px moved: for every wave length and direction a 17 x 17 matrix over the layers (the smallest change that gives the donor's bare papyrus the host's strengths AND the host's links between layers; Gaussian optimal transport), and the mean grey by layer.
  way 'raw' nothing;  'grey' each layer's mean and spread only;  'full' the map"""
import os, sys, json; os.environ.setdefault('OMP_NUM_THREADS', '1'); sys.dont_write_bytecode = True; sys.path.insert(0, 'LABS/dress/pinned')          # OWNINK's own.py, maker.py, tracer.py, found.py, copied 18:40, md5 in pinned/MD5.txt
import numpy as np, cv2; import own as O
H = 'LABS/dress'; Z, P, W = 17, 64, 1024
EDGE = np.array([0, 1.5, 2.5, 3.5, 5, 7, 9.5, 13, 17.5, 23, 29, 99.]); MID = np.array([1, 2, 3, 4.2, 6, 8.2, 11.2, 15.2, 20.2, 26, 32.]) / P; NB = len(MID); ANG = 3
def bins(n):
    k = np.fft.fftfreq(n) * P; l = np.arange(n // 2 + 1) / n * P; r = np.hypot(k[:, None], l[None]); a = np.degrees(np.arctan2(np.abs(k)[:, None], np.broadcast_to(l[None], r.shape))); return r, a          # a = 0: waves along x, 90: along y
W2 = np.outer(np.hanning(P + 2)[1:-1], np.hanning(P + 2)[1:-1]).astype(np.float32); W2 /= np.sqrt((W2 ** 2).mean()); _R, _A = bins(P); _rb = np.digitize(_R, EDGE) - 1; _ab = np.where(_A < 22.5, 0, np.where(_A > 67.5, 2, 1)); MULT = (np.where((np.arange(P // 2 + 1) % (P // 2)) == 0, 1., 2.)[None] * np.ones((P, 1))).ravel(); IX = {(b, a): np.flatnonzero((_rb.ravel() == b) & (_ab.ravel() == a) & (_R.ravel() > 0)) for b in range(NB) for a in range(ANG)}
def stats(wins, r, most=60, tops=(4, 9), least=.9999, rough=.1):
    """mean grey (17), cross strengths S (bins, 3 directions, 17, 17) of bare patches of 64 px. rough: this share of a roll's patches with the most strength under 4 px is left out, the same rule for every roll (18:42: on 0211 a tenth of the patches, torn edges, carried 83 % of it)"""
    V, T = [], []
    for q in wins:
        k4 = q.bare4 & q.open4; box = cv2.boxFilter(k4.astype(np.float32), -1, (P // 4, P // 4), anchor=(0, 0), borderType=cv2.BORDER_CONSTANT); at = np.argwhere(box[:W // 4 - P // 4 + 1, :W // 4 - P // 4 + 1] > least); n = 0          # 18:46: every px bare and open; .98 let closed px in
        for y, x in at[r.permutation(len(at))[:most * 3]] * 4:
            v = np.array(q.cut(y, x)[:, :P, :P])
            if v.shape != (Z, P, P): continue
            t = int(np.convolve(v.mean((1, 2)), np.ones(3) / 3, 'same')[1:-1].argmax()) + 1; T.append(t)
            if tops[0] <= t <= tops[1]: V.append(v); n += 1
            if n >= most: break
    S, C, M, fine = [], np.zeros((NB, ANG)), [], []
    for v in V:
        v = v.astype(np.float32); m = v.mean((1, 2)); F = np.fft.rfft2((v - m[:, None, None]) * W2).reshape(Z, -1) / P; s = np.zeros((NB, ANG, Z, Z), np.float32)
        for (b, a), i in IX.items():
            if len(i): f = F[:, i] * np.sqrt(MULT[i]); s[b, a] = (f @ f.conj().T).real; C[b, a] = MULT[i].sum()
        S.append(s / np.maximum(C, 1)[..., None, None]); M.append(m); fine.append(np.einsum('bazz->', S[-1][8:]))
    keep = np.argsort(fine)[:max(1, int(round(len(V) * (1 - rough))))]; return dict(S=np.mean([S[i] for i in keep], 0, dtype=np.float64), m=np.array(M)[keep], tops=np.bincount(T, minlength=Z), fine=np.array(fine))
def root(S, inv=False): l, U = np.linalg.eigh(S); l = np.maximum(l, 1e-9); return (U * (l ** (-.5 if inv else .5))) @ U.T
def plan(d, h, noise=.3):
    """donor's and host's numbers -> the matrices (bins, directions, 17, 17)"""
    e = noise * np.eye(Z); T = np.zeros_like(d['S'])
    for b in range(NB):
        for a in range(ANG): A, B = d['S'][b, a] + e, h['S'][b, a] + e; r, i = root(A), root(A, True); T[b, a] = i @ root(r @ B @ r) @ i
    return T
def field(T, n):
    """the matrices at every wave of an n px transform, eased between the bins and directions in their LOGARITHM (18:05: easing the matrices themselves missed where strength falls fast from wave to wave)"""
    l, U = np.linalg.eigh(T); T = (U * np.log(np.maximum(l, 1e-6))[..., None, :]) @ np.swapaxes(U, -1, -2); R, A = bins(n); lr = np.log(np.maximum(R, .5) / P); x = np.interp(lr, np.log(MID), np.arange(NB)); i = np.minimum(x.astype(int), NB - 2); f = (x - i)[..., None, None]; a = A / 45.; j = np.minimum(a.astype(int), ANG - 2); g = (a - j)[..., None, None]
    o = (1 - f) * ((1 - g) * T[i, j] + g * T[i, j + 1]) + f * ((1 - g) * T[i + 1, j] + g * T[i + 1, j + 1]); l, U = np.linalg.eigh(o); return ((U * np.exp(l)[..., None, :]) @ np.swapaxes(U, -1, -2)).astype(np.float32)
def short(F, n, full=24, end=56):
    """version 3: the filter's reach is cut to 'end' px with a soft edge, so that with a margin of n / 4 px nothing wraps round a tile's rim (coarse waves hold 100,000 times the power of the finest: a faint tail of them drowned the fine waves in version 2)"""
    k = np.fft.irfft2(np.moveaxis(F, (2, 3), (0, 1)), (n, n)); d = np.minimum(np.arange(n), n - np.arange(n)); r = np.hypot(d[:, None], d[None]); return np.moveaxis(np.fft.rfft2(k * np.where(r < full, 1, np.where(r > end, 0, .5 + .5 * np.cos(np.pi * (r - full) / (end - full))))).real, (0, 1), (2, 3)).astype(np.float32)
class Dresser:
    def __init__(s, donor, host, way='full', tile=256, cut=True): s.way, s.md, s.mh, s.n = way, donor['m'].mean(0), host['m'].mean(0), tile; s.T = plan(donor, host); s.G = np.sqrt(np.array([host['S'][:, :, z, z].sum() / donor['S'][:, :, z, z].sum() for z in range(Z)]))[:, None, None].astype(np.float32); s.F = None if way != 'full' else short(field(s.T, tile), tile) if cut else field(s.T, tile)
    def __call__(s, v):
        """whole window (17, H, W) uint8, closed px 0 -> the same px dressed"""
        shut = (v == 0).any(0)
        if s.way == 'raw': return np.array(v)
        x = v.astype(np.float32) - s.md[:, None, None].astype(np.float32)
        if shut.any(): x[:, shut] = 0
        if s.way == 'grey': o = x * s.G
        else:
            n, m = s.n, s.n // 4; o = np.empty_like(x); y = np.pad(x, ((0, 0), (m, m + n), (m, m + n)), mode='reflect'); step = n - 2 * m
            for a in range(0, v.shape[1], step):
                for b in range(0, v.shape[2], step): t = np.moveaxis(np.fft.rfft2(y[:, a:a + n, b:b + n]), 0, -1).astype(np.complex64); t = np.matmul(s.F, np.stack([t.real, t.imag], -1)); q = np.fft.irfft2(np.moveaxis(t[..., 0] + 1j * t[..., 1], -1, 0), (n, n))[:, m:m + step, m:m + step]; e = o[:, a:a + step, b:b + step]; e[:] = q[:, :e.shape[1], :e.shape[2]]
        o = np.clip(np.rint(o + s.mh[:, None, None]), 1, 255).astype(np.uint8); o[:, shut] = 0; return o
class Dressed:
    """a donor's window in the host's look, with everything OWNINK's maker asks of a window"""
    def __init__(s, w, D): s.id = w.id; s.tiles = w.tiles; s.v = D(np.asarray(w.v)); s.b, s.open, s.bare, s.bare4, s.open4 = w.b, w.open, w.bare, w.bare4, w.open4; s.low = np.rint(O.quarter(s.v).mean((2, 4), dtype=np.float32)).astype(np.uint8)
    cut = O.Win.cut
def compare(a, b):
    """how far two sets of bare numbers lie apart: rms of ln strength over bins, directions, layers; rms gap in the likeness of neighbouring layers; rms gap in mean grey"""
    la, lb = (np.log(np.einsum('bazz->baz', q['S']) + .3) for q in (a, b)); k = lambda q: np.stack([q['S'][..., z, z + 1] / np.sqrt(q['S'][..., z, z] * q['S'][..., z + 1, z + 1] + 1e-6) for z in range(Z - 1)], -1)[:8]; return dict(strength=round(float(np.sqrt(((la - lb) ** 2).mean())), 3), links=round(float(np.sqrt(((k(a) - k(b)) ** 2).mean())), 3), grey=round(float(np.sqrt(((a['m'].mean(0) - b['m'].mean(0)) ** 2).mean())), 1))

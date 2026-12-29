"""lab ink0211 twin.py (the test page): lab fine's 0139 / 0814 patches seen in the 2.399 um / 78 keV scan of the same traced sheet, brought to the 9.362 um grid like our Paris 4 kit (mean over 9.362 um in depth, linear in the sheet), lined up on the papyrus outside the letters.
prep I N -> out of window I mod N: big/twin/T_<window>.npz (X (n, 4, 17, 128, 128) uint8, shift (n, 4, corr dz dy dx), prof (n, 4, core / deep / ring / core FINE^2, 109 layers of 2.399 um)) | test | list"""
import os, sys, json
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ[v] = '1'
import numpy as np, cv2; cv2.setNumThreads(1)
D = 'DISK/LAB_INK0211_twin_dl'; H = 'LABS/ink0211'; F = 'LABS/fine/big'
R = 9.362 / 9.596; DZ = 9.362 / 2.399; NZ = 109; L0 = 6; C = 64; P = 10          # pack layer l = layer 6 + l of the 28 of the 9.362 um render; both renders are centred on the sheet
def cum(V): return np.concatenate([np.zeros((1,) + V.shape[1:], np.float32), np.cumsum(V, 0, dtype=np.float32)])
def depth(S, dz):
    """S = cum(V), V (109, h, w) -> (17, h, w): mean over one 9.362 um layer, centre of layer l shifted by dz layers. Depth mean and in-sheet sampling are both linear, so their order doesn't matter"""
    at = lambda z: (lambda i, f: S[i] * (1 - f) + S[i + 1] * f)(min(max(int(np.floor(z)), 0), NZ - 1), min(max(z - np.floor(z), 0), 1)); mid = NZ / 2
    return np.stack([(at(mid + (l + L0 - 13.5 + dz + .5) * DZ) - at(mid + (l + L0 - 13.5 + dz - .5) * DZ)) / DZ for l in range(17)])
def sheet(V, oy, ox, Y, X, n):
    """V on the level 2 grid with origin (oy, ox); sample n x n px of the 9.362 um grid from full-window px (Y, X)"""
    r = ((Y + np.arange(n) + .5) * R - .5 - oy).astype(np.float32); c = ((X + np.arange(n) + .5) * R - .5 - ox).astype(np.float32); gx, gy = np.meshgrid(c, r); return np.stack([cv2.remap(v, gx, gy, cv2.INTER_LINEAR) for v in V])
def hp(a): a = np.moveaxis(a, 0, -1).astype(np.float32); return np.moveaxis(cv2.GaussianBlur(a, (0, 0), 1.) - cv2.GaussianBlur(a, (0, 0), 6.), -1, 0)
def cc(a, b, m): a, b = a[:, m], b[:, m]; a, b = a - a.mean(1, keepdims=True), b - b.mean(1, keepdims=True); return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-9))
def align(ref, V, oy, ox, Y, X, m, first=(0., 0., 0.), wide=True):
    """V = cum(fine scan) -> corr, shift (dz, dy, dx) that brings it onto ref (17, 128, 128), judged on px m only"""
    q = hp(ref); best = (-9, *first)
    for dz in np.arange(-3, 3.1, 1.) if wide else first[0] + np.array([-.5, 0, .5]):
        b = hp(sheet(depth(V, dz), oy, ox, Y - P + first[1], X - P + first[2], 2 * C + 2 * P)); w = np.where(m, 1, 0).astype(np.float32); sc = 0
        for l in range(2, 15): sc = sc + cv2.matchTemplate(b[l], q[l] * w, cv2.TM_CCORR)
        i = np.unravel_index(sc.argmax(), sc.shape); c = cc(q[2:15], b[2:15, i[0]:i[0] + 2 * C, i[1]:i[1] + 2 * C], m); best = max(best, (c, float(dz), first[1] + i[0] - P, first[2] + i[1] - P))
    c, dz, dy, dx = best
    for step in (.5, .25):
        for k in range(3):
            T = [(dz + a * step * (k == 0), dy + a * step * (k == 1), dx + a * step * (k == 2)) for a in (-1, 1)]
            for t in T: v = cc(q[2:15], hp(sheet(depth(V, t[0]), oy, ox, Y + t[1], X + t[2], 2 * C))[2:15], m); (c, dz, dy, dx) = max((c, dz, dy, dx), (v, *t))
    return c, dz, dy, dx
def block(w):
    B, A = np.load(f'{D}/{w}_blocks.npy'), np.load(f'{D}/{w}.npy', mmap_mode='r'); return {tuple(b): i for i, b in enumerate(B.tolist())}, A
def region(ix, A, y0, y1, x0, x1):
    p, q = range(y0 // 128, (y1 - 1) // 128 + 1), range(x0 // 128, (x1 - 1) // 128 + 1); V = np.concatenate([np.concatenate([np.array(A[ix[a, b]]) if (a, b) in ix else np.zeros((NZ, 128, 128), np.uint8) for b in q], 2) for a in p], 1); return V.astype(np.float32), p[0] * 128, q[0] * 128
def prep(I, N):
    W = {w['win']: w for w in json.load(open('LABS/first_painters/data/cgen5/pack/MANIFEST_V5.json'))['windows']}; M = np.load(f'{F}/FM_clearS.npz'); Z = np.load(f'{F}/F_clearS.npy', mmap_mode='r'); L = sorted(set(M['win'].tolist())); os.makedirs(f'{H}/big/twin', exist_ok=True); sdA, badA = M['sd'], M['bad']
    for w in L[I::N]:
        f = f'{H}/big/twin/T_{w}.npz'
        if os.path.exists(f) or not os.path.exists(f'{D}/{w}_blocks.npy'): continue
        ix, A = block(w); m = W[w]; J = np.flatnonzero(M['win'] == w); O = np.zeros((len(J), 4, 17, 128, 128), np.uint8); sh = np.zeros((len(J), 4, 4)); wide = []; first = None; PR = np.full((len(J), 4, 4, NZ), np.nan, np.float32); box = np.zeros((128, 128), bool); box[32:96, 32:96] = True
        for n, i in enumerate(J):
            for a in range(4):
                Y, X = m['y0'] + M['yx'][i, a, 0] - C, m['x0'] + M['yx'][i, a, 1] - C; r = lambda v: (int((v - P - 12) * R), int((v + 128 + P + 12) * R) + 2); V, oy, ox = region(ix, A, *(max(q, 0) for q in r(Y)), *(max(q, 0) for q in r(X))); a0 = max(0, r(Y)[0] - oy), max(0, r(X)[0] - ox); V = V[:, a0[0]:a0[0] + 172, a0[1]:a0[1] + 172]; oy, ox = oy + a0[0], ox + a0[1]; V = cum(V); ref = np.array(Z[i, a]).astype(np.float32); out = (sdA[i] > 2) & ~badA[i] if a == 0 else ~badA[i]
                if out.sum() < 1500: out = sdA[i] > 0
                s = align(ref, V, oy, ox, Y, X, out) if first is None or len(wide) < 6 else align(ref, V, oy, ox, Y, X, out, first, False); sh[n, a] = s; wide.append(s[1:]) if len(wide) < 6 else None; first = np.median(wide, 0) if len(wide) == 6 else first; O[n, a] = np.clip(np.rint(sheet(depth(V, s[1]), oy, ox, Y + s[2], X + s[3], 128)), 0, 255); q = sheet(np.diff(V, axis=0), oy, ox, Y + s[2], X + s[3], 128); sd = sdA[i]; ok = ~badA[i] & (sd > 0); reg = [(sd <= -2) & box, sd <= -9, (sd > 5) & (sd <= 16) & ok]
                for b, k in enumerate(reg): PR[n, a, b] = q[:, k].mean(1) if k.sum() >= 40 else np.nan
                hq = np.moveaxis(q, 0, -1); hq = hq - cv2.GaussianBlur(hq, (0, 0), 2., borderType=cv2.BORDER_REFLECT_101); PR[n, a, 3] = (hq[reg[0]] ** 2).mean(0) if reg[0].sum() >= 40 else np.nan
        np.savez(f, X=O, shift=sh, idx=J, prof=PR); print(w, len(J), 'corr median', np.median(sh[..., 0]).round(3), 'min', sh[..., 0].min().round(3), 'shift median (dz, dy, dx)', np.median(sh[..., 1:], (0, 1)).round(2).tolist(), 'spread', sh[..., 1:].std((0, 1)).round(2).tolist(), flush=True)
def test():
    g = np.random.default_rng(3); n = 260; V = g.normal(0, 1, (NZ, n, n)).astype(np.float32); from scipy.ndimage import gaussian_filter as gf; V = gf(V, (4, 1.5, 1.5)); V = V / V.std() * 15 + 100; S = cum(V); ref = sheet(depth(S, .75), 0, 0, 40 + 1.5, 50 - 2.25, 128); s = align(ref + g.normal(0, 3, ref.shape), S, 0, 0, 40, 50, np.ones((128, 128), bool)); print('planted shift (.75, 1.5, -2.25) found', np.round(s, 2).tolist()); assert np.abs(np.array(s[1:]) - (.75, 1.5, -2.25)).max() <= .25
    ramp = np.repeat(np.arange(NZ, dtype=np.float32)[:, None, None], 4, 1); ramp = np.repeat(ramp, 4, 2); d = depth(cum(ramp), 0)[:, 0, 0]; print('depth ramp: layer 7.5 of the pack = middle', (d[7] + d[8]) / 2, 'step', d[8] - d[7])
if __name__ == '__main__': test() if sys.argv[1] == 'test' else prep(int(sys.argv[2]), int(sys.argv[3]))

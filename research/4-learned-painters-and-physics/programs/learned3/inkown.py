"""lab learned3 inkown.py: version 9 with the papyrus's OWN finest detail turned up (the test page, BETTER than version 9 on both sides by reader-free judges: -.024 [-.036, -.014] on B, -.035 [-.049, -.021] on A; still told from real ink in .60 of pairs).
  paint(outline, bare, k, side, look='P4')        numpy, one patch: ink.py's paint, then own()
  paint_t(x, M, z, T, which, **k)                 torch, a batch: inkt.py's paint, then own_t(); same arguments
own(h, p, K): everything coarser than a 1 px blur stays version 9's; its fine part, the host's detail sharpened unevenly from place to place, goes, and the host's own fine detail is turned up evenly instead, per layer to version 9's fine strength in this letter. Full from 2 px inside the edge, nothing from 4 px outside.
ink.py and inkt.py are used unchanged. The spot's own fibres drive the paint: BRING A NEW BARE SPOT EVERY TIME. Report-only until checked. No reader has seen it.   python -I inkown.py test | speed"""
import sys, os
if __name__ == '__main__':
    for v in ('OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ.setdefault(v, '1')
sys.path.insert(0, 'LABS/learned3/code'); import numpy as np, cv2, ink as N
XW, YW = (-2., 4.), (1., 0.); SIGNED = N.MOD['clearink_v9b.py'].signed
def core(sd): return sd <= (-2 if (sd <= -2).sum() >= 40 else 0)          # as measured in sharp.py
def _fine(y): return y - cv2.GaussianBlur(y, (0, 0), 1.)
def own(h, p, K):
    """h, p (17, H, W) host and version 9's patch -> uint8 patch"""
    K = np.asarray(K, bool)
    if not K.any(): return np.asarray(h).copy()
    sd = SIGNED(K); a = np.ascontiguousarray(np.moveaxis(np.asarray(h), 0, -1)).astype(np.float32); b = np.ascontiguousarray(np.moveaxis(np.asarray(p), 0, -1)).astype(np.float32); near0 = cv2.dilate((a <= 0).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0; m = core(sd); fh, fp, fd = _fine(a), _fine(b), _fine(b - a); g = []
    for l in range(17): q = m & ~near0[..., l]; g.append(np.sqrt(fp[q, l].var() / (fh[q, l].var() + 1e-3)) if q.sum() >= 20 else 1.)
    w = np.interp(sd, XW, YW).astype(np.float32)[..., None]; y = b - fd + w * (np.float32(g) - 1) * fh; y = np.where(near0, b, y); return np.moveaxis(np.where(a > 0, np.clip(np.rint(y), 1, 255), 0), -1, 0).astype(np.uint8)
def paint(outline, bare, k, side, look='P4'): return own(bare, N.paint(outline, bare, k, side, look), outline)
def own_t(x, y, M):
    """x host, y version 9's patch (n, 17, H, W) float, M (n, H, W) outline -> float patch, same numbers as own() before rounding"""
    import torch, torch.nn.functional as F, inkt as T
    sd = T.signed(M, torch.zeros(len(M), dtype=torch.bool, device=M.device)).float(); fine = lambda v: v - T.G(v, 1.); fl = lambda c: (sd <= c); n2 = fl(-2).flatten(1).sum(1); m = torch.where((n2 >= 40)[:, None, None], fl(-2), fl(0))[:, None]; near0 = F.max_pool2d((x <= 0).float(), 9, 1, 4) > 0; q = (m & ~near0).float(); c = q.sum((2, 3)); fh, fp, fd = fine(x), fine(y), fine(y - x)
    def var(v): mu = (v * q).sum((2, 3)) / c.clamp(min=1); return (((v - mu[..., None, None]) ** 2) * q).sum((2, 3)) / c.clamp(min=1)
    g = torch.where(c >= 20, (var(fp) / (var(fh) + 1e-3)).sqrt(), torch.ones_like(c)); w = ((4 - sd) / 6).clamp(0, 1)[:, None]; o = y - fd + w * (g - 1)[..., None, None] * fh; o = torch.where(near0, y, o).clamp(1, 255); o = torch.where(x > 0, o, 0. * o); return torch.where(M.flatten(1).any(1)[:, None, None, None], o, x)
def paint_t(x, M, z, T, which, **k): import inkt; return own_t(x.float(), inkt.paint(x, M, z, T, which, **k), M)
def test():
    import torch, inkt as T; torch.set_num_threads(1); g = np.random.default_rng(921900); r = []; W = [N._world(g) for _ in range(8)]
    for s in 'AB':
        P = [paint(K, h, 910000 + i, s) for i, (h, K) in enumerate(W)]; far = [cv2.distanceTransform((~K).astype(np.uint8), 2, 5) > 12 for _, K in W]; r += [(f'{s}: nothing changes over 12 px outside', all((p == h)[:, f].all() for p, (h, _), f in zip(P, W, far))), (f'{s}: same inputs, same bytes', np.array_equal(P[0], paint(W[0][1], W[0][0], 910000, s))), (f'{s}: another k, another patch', not np.array_equal(P[0], paint(W[0][1], W[0][0], 910001, s))), (f'{s}: no outline, no change', np.array_equal(paint(0 * W[0][1], W[0][0], 1, s), W[0][0]))]
        h, K = W[1]; h0 = h.copy(); h0[:, 40:60, 40:60] = 0; p0 = paint(K, h0, 5, s); r.append((f'{s}: empty CT stays empty, papyrus never becomes 0', bool((p0[h0 == 0] == 0).all() and (p0[h0 > 0] > 0).all())))
        fs, sh = [], []
        for i, (h, K) in enumerate(W): v = N.paint(K, h, 910000 + i, s); m = core(SIGNED(K)); f = lambda u: _fine(np.moveaxis(u, 0, -1).astype(np.float32).copy())[m]; fh, fv, fo = f(h), f(v), f(P[i]); fs.append(np.abs(np.log(fo.std(0) / fv.std(0)))[7:12].max()); sh.append([np.mean([np.corrcoef(a[:, l], fh[:, l])[0, 1] for l in range(7, 12)]) for a in (fv, fo)])
        sh = np.mean(sh, 0); r += [(f'{s}: fine strength stays version 9\'s, largest gap {max(fs):.3f} (bar .10)', max(fs) < .1), (f'{s}: fine detail follows the host more closely: correlation {sh[1]:.3f}, version 9 {sh[0]:.3f}', sh[1] > sh[0])]
        X = torch.from_numpy(np.stack([h for h, _ in W])).float(); M = torch.from_numpy(np.stack([K for _, K in W])); V = torch.from_numpy(np.stack([N.paint(K, h, 910000 + i, s) for i, (h, K) in enumerate(W)])).float(); d = np.abs(own_t(X, V, M).numpy() - np.stack(P)); r.append((f'{s}: torch and numpy agree, largest gap {d.max():.2f} grey, mean {d.mean():.3f} (rounding alone: .5)', d.max() < 1.01)); D = np.abs(paint_t(X, M, T.normals(range(910000, 910008), s), T.tables([('P4', s)]), torch.zeros(8, dtype=torch.long)).numpy() - np.stack(P)); r.append((f'{s}: whole batch painter against the single one, largest gap {D.max():.2f} grey (bar 2)', D.max() < 2.01))
    for n, q in r: print('PASS' if q else 'FAIL', n)
def speed():
    import time; g = np.random.default_rng(1); h, K = N._world(g); t = time.process_time(); [paint(K, h, i, 'A') for i in range(20)]; a = time.process_time() - t; t = time.process_time(); [N.paint(K, h, i, 'A') for i in range(20)]; print(f'one core, 128 px: {20 / a:.0f} patches a second (version 9 alone {20 / (time.process_time() - t):.0f})')
if __name__ == '__main__': dict(test=test, speed=speed)[sys.argv[1]]()

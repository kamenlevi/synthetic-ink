"""lab learned3 inkt.py: lab match's FULL ink formula for whole batches in torch (CPU or graphics card), the same numbers as its own clearink.py.
    T = tables([('P4', 'A'), ('0139', 'A'), ...], device)          one row a look; a letter picks its row with `which`
    y = paint(x, M, z, T, which, dF=0, dd=0, dz=0)                  -> painted, float grey 0..255 (round it, or add your scanner first)
x (n, 17, H, W) bare papyrus in grey; M (n, H, W) outline; z (n, 4) standard normals = the letter's own strength, brightness, depth and speck share (new ones for every letter); which (n,) row of T.
FROM OUTSIDE, each (n,) or a number: dF, dd = log factors on sharpening and brightness, dz = layers deeper (+) or shallower (-). So a stream can aim at hard strengths and depths.
bare twin: the same call with M all False gives x back unchanged. Nothing changes 11 px or more outside the outline; empty CT (0) stays empty.
Same tables, seeds and formula as learned3/code/ink.py; normals(ks, side) gives that function's random numbers.   python -I inkt.py test | speed"""
import sys, os
if __name__ == '__main__':
    for v in ('OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ.setdefault(v, '1')
sys.path.insert(0, 'LABS/learned3/code'); import json, numpy as np, torch, torch.nn.functional as F, ink as N
KEY = ('g', 'h', 's', 'd', 'ref0'); XS, YS = N.XS, N.YS
def _k1(s, r, dev): t = torch.arange(-r, r + 1, dtype=torch.float32, device=dev); k = torch.exp(-.5 * (t / s) ** 2); return k / k.sum()
def _sep(x, kx, ky):
    n, L, H, W = x.shape; y = x.reshape(n * L, 1, H, W)
    if kx is not None: r = len(kx) // 2; y = F.conv2d(F.pad(y, (r, r, 0, 0), mode='reflect'), kx[None, None, None])
    if ky is not None: r = len(ky) // 2; y = F.conv2d(F.pad(y, (0, 0, r, r), mode='reflect'), ky[None, None, :, None])
    return y.reshape(n, L, H, W)
def G(x, s): k = _k1(s, round(4 * s), x.device); return _sep(x, k, k)          # the same kernel lengths as cv2.GaussianBlur on float pictures
def interp(x, xp, fp):
    """np.interp with its own fp (n, m) and xp (n, m) per letter; x (n, ...)"""
    n, m = xp.shape; q = x.reshape(n, -1); i = torch.searchsorted(xp.contiguous(), q.contiguous(), right=True).clamp(1, m - 1); x0, x1 = xp.gather(1, i - 1), xp.gather(1, i); y0, y1 = fp.gather(1, i - 1), fp.gather(1, i); t = ((q - x0) / (x1 - x0)).clamp(0, 1); return (y0 + t * (y1 - y0)).reshape(x.shape)
def _far(on, R):
    """distance of every px to the nearest px of `on`, exact up to R px (then R + 1). on (n, H, W) bool"""
    big = float((R + 1) ** 2); n, H, W = on.shape; a = torch.where(on, 0., big); d = a
    for k in range(1, R + 1): d = torch.minimum(d, torch.minimum(F.pad(a, (0, k), value=big)[:, :, k:], F.pad(a, (k, 0), value=big)[:, :, :W]) + k * k)
    e = d
    for k in range(1, R + 1): e = torch.minimum(e, torch.minimum(F.pad(d, (0, 0, 0, k), value=big)[:, k:], F.pad(d, (0, 0, k, 0), value=big)[:, :H]) + k * k)
    return e.clamp(max=big).sqrt()
def signed(M, rim):
    """px from the edge, minus inside, exact between -31 and 12; rim (n,) True = the crop's own border counts as an edge (version 8), False = it does not (version 9)"""
    out = _far(M, 12); a = _far(~M, 31); H, W = M.shape[1:]; yy, xx = torch.arange(H, device=M.device), torch.arange(W, device=M.device); b = torch.minimum(torch.minimum(yy, H - 1 - yy)[:, None], torch.minimum(xx, W - 1 - xx)[None]) + 1.; return out - torch.where(M, torch.where(rim[:, None, None], torch.minimum(a, b[None]), a), 0. * a)
def tables(looks, dev='cpu'):
    L = []
    for look, side in looks: L.append((json.load(open(f'{N.Z}/{N.LOOK[look][1] % side}')), N.LOOK[look][0] == 'clearink_v8.py'))
    f = lambda v: torch.tensor(np.stack(v).astype(np.float32), device=dev); EB = [(t.get('wb_px', XS), t.get('wb_w', YS)) for t, _ in L]; m = max([len(t['wf_px']) for t, _ in L] + [len(q) for q, _ in EB]); pad = lambda v, step: np.r_[np.array(v, float), v[-1] + step * np.arange(1, m - len(v) + 1)]
    T = {k: f([np.array(t[k]) for t, _ in L]) for k in KEY}; T.update(wx=f([pad(t['wf_px'], 1.) for t, _ in L]), ww=f([pad(t['wf_w'], 0.) for t, _ in L]), bx=f([pad(q, 1.) for q, _ in EB]), bw=f([pad(v, 0.) for _, v in EB]), own=torch.tensor(['wb_px' in t for t, _ in L], device=dev), old=torch.tensor([o for _, o in L], device=dev), b=f([np.broadcast_to(np.array(t['b'], float), 17) for t, _ in L]), **{k: f([np.array(t[k]) for t, _ in L]) for k in ('p', 'q', 'r')}, edge=f([np.array(t.get('edge_in', 0.)) for t, _ in L]), sp=f([np.array([t['spread'].get(k, 0.) for k in 'Fdzb']) for t, _ in L])); return T
def normals(ks, side, look='P4'): m = 3 if N.LOOK[look][0] == 'clearink_v8.py' else 4; return torch.from_numpy(np.stack([np.r_[np.random.default_rng([int(k), ord(side)]).standard_normal(m), np.zeros(4 - m)] for k in ks]).astype(np.float32))
def _shift(a, dz):          # a (n, m, 17) taken at layer l - dz, 0 outside (as np.interp(L - dz, L, a, left=0, right=0))
    L = torch.arange(17., device=a.device); q = (L[None] - dz[:, None]); i = q.floor().clamp(0, 15).long()[:, None].expand(a.shape); t = (q[:, None] - i).clamp(0, 1); return (a.gather(2, i) * (1 - t) + a.gather(2, i + 1) * t) * ((q >= 0) & (q <= 16))[:, None]
def change(x, M, z, T, which, dF=0., dd=0., dz=0.):
    x = x.float(); n = len(x); dev = x.device; c = {k: v[which] for k, v in T.items()}; ex = lambda v: v[:, :, None, None]; sp = c['sp']; ln = lambda j, d: torch.exp(sp[:, j] * z[:, j] - .5 * sp[:, j] ** 2 + d); old = c['old']; dzl = sp[:, 2] * z[:, 2] + dz; M = M.bool()
    sd = signed(M, old); sd = torch.where(M.any(2).any(1)[:, None, None], sd, 99. + 0 * sd); on = (sd < XS[-1]).float(); se = sd - c['edge'][:, None, None]; wb = interp(torch.where(c['own'][:, None, None], se, sd), c['bx'], c['bw']) * on; wf = interp(se, c['wx'], c['ww']) * on; ok = (x > 0).float(); hole = not bool(ok.all()); B = (lambda a, s: G(a, s) / G(ok, s).clamp(min=.02)) if hole else G
    g1, g2, g4 = B(x, 1.), B(x, 2.), B(x, 4.); g = c['g'] * c['s'][:, None]; moved = (dzl != 0)[:, None, None]; g = torch.where(moved, _shift(g, dzl), g); d = torch.where(moved[:, 0], interp(torch.arange(17., device=dev)[None] - dzl[:, None], torch.arange(17., device=dev).expand(n, -1), c['d']), c['d']); Y = 0.
    for b, X in enumerate((x - g1, g1 - g2, g2 - g4)):
        X = X * ok; Q = X.clone()
        for k in (1, 2, 3): h = c['h'][:, b, k - 1][:, None, None, None]; Q[:, k:] += h * X[:, :-k]; Q[:, :-k] += h * X[:, k:]
        Y = Y + Q * ex(g[:, b])
    Y = Y * ok; f = (x - g2) * ok; m = (wf > 0).float()[:, None]; N_ = m.sum((2, 3)).clamp(min=1); av = lambda a: (a * m).sum((2, 3)) / N_; ref = torch.sqrt(av(f * f) + 1e-3); sob = lambda a, k: F.conv2d(F.pad(a.reshape(-1, 1, *a.shape[2:]), (1, 1, 1, 1), mode='reflect'), k).reshape(a.shape); S = torch.tensor([[-1., 0, 1], [-2, 0, 2], [-1, 0, 1]], device=dev)[None, None]
    r = ((av(sob(f, S) ** 2) / av(sob(f, S.transpose(2, 3)) ** 2).clamp(min=1e-6)) ** (c['q'][:, None] / 2)).clamp(.25, 4); k = _k1(1.4, 5, dev); Y = Y + (Y - _sep(Y, k, None)) * ex(1 / torch.sqrt(r) - 1) + (Y - _sep(Y, None, k)) * ex(torch.sqrt(r) - 1)
    Y = Y * ((ex(ref) / torch.sqrt(B(f * f, 3.).clamp(min=0) + 1e-3)) ** c['p'][:, None, None, None]).clamp(.2, 4.); lo = torch.where(old, -2.5, 0.)[:, None, None, None]; Y = Y * (1 + ex(c['b'] + (sp[:, 3] * z[:, 3])[:, None]) * torch.maximum(f / ex(ref), lo).clamp(max=2.5)); Y = Y * ex(((c['ref0'] / ref) ** c['r'][:, None]).clamp(.4, 2.5))
    return (wf[:, None] * Y * ln(0, dF)[:, None, None, None] + wb[:, None] * ex(d) * ln(1, dd)[:, None, None, None]) * ok
def paint(x, M, z, T, which, **k): x = x.float(); y = (x + change(x, M, z, T, which, **k)).clamp(1, 255); return torch.where(x > 0, y, 0. * y)
def test():
    import time; torch.set_num_threads(1); t0 = time.time(); r = []; g = np.random.default_rng(916000); W = [N._world(g) for _ in range(8)]; W[2][0][:, 55:59, 60:66] = 0; K = np.stack([k for _, k in W]); K[5, :60, 50:70] = True; X = np.stack([b for b, _ in W]); x, M = torch.from_numpy(X), torch.from_numpy(K); look = [('P4', 'A'), ('P4', 'B'), ('0139', 'A'), ('0139', 'B'), ('P4v8', 'A'), ('P4v8', 'B')]; T = tables(look)
    for v8 in (True, False): m = N.MOD['clearink_v8.py' if v8 else 'clearink_v9b.py']; a = signed(M, torch.full((8,), v8)).numpy(); b = np.stack([m.signed(k) for k in K]); w = (b > -31) & (b < 12); r.append((f"px from the edge as in version {8 if v8 else 9}: largest difference {np.abs(a - b)[w].max():.1e}", np.abs(a - b)[w].max() < 1e-3))
    for j, (l, s) in enumerate(look):
        ks = np.arange(8) + 40 * j; mod, f = N.LOOK[l]; m = N.MOD[mod]; f %= s; y = paint(x, M, normals(ks, s, l), T, torch.full((8,), j)).round().numpy().astype(int); R = np.stack([N.paint(K[i], X[i], int(ks[i]), s, l) for i in range(8)]).astype(int); e = np.abs(y - R); ch = np.abs(R - X) > 0; r.append((f'{l} side {s}: painted px equal to lab match\'s code {100 * (e == 0).mean():.2f} %, in the changed px {100 * (e[ch] == 0).mean():.2f} %, largest difference {e.max()} grey', e.max() <= 1 and (e[ch] == 0).mean() > .97))
    z = normals(range(8), 'A', '0139'); wh = torch.tensor([0, 1, 2, 3] * 2); y = paint(x, M, z, T, wh); one = torch.cat([paint(x[i:i + 1], M[i:i + 1], z[i:i + 1], T, wh[i:i + 1]) for i in range(8)]); q = torch.from_numpy(np.stack([N.I.signed(k) for k in K])) >= 11
    r += [(f'mixed looks in one batch = one at a time: largest difference {(y - one).abs().max():.1e}', (y - one).abs().max() < 1e-2), ('no outline: the bare spot comes back unchanged', torch.equal(paint(x, 0 * M, z, T, wh), x.float())), ('nothing changes 11 px or more outside', not bool((y != x)[q[:, None].expand_as(x)].any())), ('empty px stay empty', torch.equal(y == 0, x == 0))]
    D = lambda **k: change(x, M, z, T, wh, **k); inn = torch.from_numpy(np.stack([N.I.signed(k) for k in K]) < -4)[:, None].expand_as(x); c0, c1, c2 = D(), D(dd=.5, dF=.5), D(dz=2.); L = torch.arange(17.)[None, :, None, None]; cen = lambda c: float((c.abs() * L * inn).sum() / (c.abs() * inn).sum()); r += [(f'outside dials: strength x {float((c1[inn].abs().mean() / c0[inn].abs().mean())):.3f} (asked 1.649)', abs(float(c1[inn].abs().mean() / c0[inn].abs().mean()) - 1.6487) < .01), (f'2 layers deeper moves the ink {cen(c2) - cen(c0):.2f} layers', 1. < cen(c2) - cen(c0) < 2.3)]
    for n, k in r: print('PASS' if k else 'FAIL', n)
    print(sum(bool(k) for _, k in r), 'of', len(r), f'| {time.time() - t0:.0f} s'); sys.exit(0 if all(k for _, k in r) else 1)
def speed(dev='cpu', n=8, H=96, reps=8):          # batches of 32 peak at 1.6 GB on the CPU
    import time, resource; torch.set_num_threads(1); T = tables([('P4', 'A'), ('0139', 'A')], dev); g = torch.Generator().manual_seed(1); x = (110 + 10 * torch.randn(n, 17, H, H, generator=g)).clamp(1, 255).to(dev); M = torch.zeros(n, H, H, dtype=torch.bool, device=dev); M[:, H // 4:3 * H // 4, H // 2 - 10:H // 2 + 10] = True; w = torch.arange(n, device=dev) % 2; z = torch.randn(n, 4, generator=g).to(dev); paint(x[:2], M[:2], z[:2], T, w[:2]); t = time.perf_counter(); c = time.process_time()
    for _ in range(reps): paint(x, M, z, T, w)
    print(f'{dev}: {H} x {H}, batches of {n}: {1e3 * (time.process_time() - c) / n / reps:.1f} ms of CPU a letter, {1e3 * (time.perf_counter() - t) / n / reps:.1f} ms on the clock; peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9:.2f} GB')
if __name__ == '__main__': test() if sys.argv[1] == 'test' else speed()

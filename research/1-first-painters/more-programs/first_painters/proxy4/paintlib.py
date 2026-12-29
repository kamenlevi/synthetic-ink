"""The ONE painting routine of A3's and V2's pre-painted deltas (the judge the test rules(a)(b)(e)). gen() is delta5.py's gen() (md5 597da3d4), the sampler that made every delta the two painters were screened and calibrated on: midpoint, 16 steps, noise per item from its own seed, noise coloured on the CPU on every device, float values inside the halo before rounding. It has NO autocast; cg5.generate (half precision on CUDA) is never called. The only change: device and steps are arguments instead of globals.
delta = P(ink) - P(no ink), same noise, base w. Strength and depth are NOT applied here; they are drawn at use."""
import hashlib, numpy as np, torch
import cg5
STEPS = 16; SCALE = 128.                                                                     # stored as int16 = round(delta x 128): 1 / 256 grey at most from the float, range +-255.99
CKPT = {0: ('fold0/final_w.pt', 1.0), 1: ('fold1/final_w.pt', 2.5)}                          # base w: the test rules / (33)
CG5_MD5 = 'a749a0a0a68289356a1e8add2cdbb106'
def full_precision(net=None):
    torch.backends.cudnn.allow_tf32 = False; torch.backends.cuda.matmul.allow_tf32 = False
    assert not torch.backends.cudnn.allow_tf32 and not torch.backends.cuda.matmul.allow_tf32 and not torch.is_autocast_enabled(), 'REFUSED: not full precision'; t = [] if net is None else sorted({str(p.dtype) for p in net.parameters()}); assert net is None or t == ['torch.float32'], 'REFUSED: not full precision'
    return dict(cudnn_tf32=False, matmul_tf32=False, autocast=False, painter_params=t)
def load(path, model, device):
    """EMA weights of a frozen checkpoint; w is set to the base value, not to the one in the file"""
    assert cg5.md5f(cg5.__file__) == CG5_MD5; k = torch.load(path, map_location='cpu', weights_only=False); assert k['cfg']['fold'] == model; m = cg5.build(tuple(k['cfg']['ch'])); m.load_state_dict(k['ema']); m.prior = torch.from_numpy(np.asarray(k['prior']['L'])); m.w = CKPT[model][1]; m = m.eval().to(device); print('precision', full_precision(m), 'w', m.w, flush=True); return m, k
def color(x, L): return cg5.color(x.cpu(), L.cpu()).to(x.device)
def gen(net, xs, Ms, Ts, seeds, paps, device, steps=STEPS):
    NL, RS = cg5.NL, cg5.RS; w = float(net.w); P = [cg5.prep(x, M, T, p) for x, M, T, p in zip(xs, Ms, Ts, paps)]; c = torch.from_numpy(np.stack([p[0] for p in P])).to(device); m = c[:, 2 * NL:2 * NL + 1]
    z = torch.from_numpy(np.stack([np.random.default_rng(int(s)).standard_normal(x.shape, dtype=np.float32) for s, x in zip(seeds, xs)])).to(device); z = color(z, net.prior) * m; hot = [i for i, (M, T) in enumerate(zip(Ms, Ts)) if (T[M] > 0).any()] if w != 1 else []
    if hot: c0 = c[hot].clone(); c0[:, 2 * NL + 1:2 * NL + 2] *= 1 - m[hot]
    def vel(z, t):
        v = net(z, torch.full((len(z),), t, device=device), c).float(); assert v.dtype == torch.float32 and not torch.is_autocast_enabled()
        if hot: u = net(z[hot], torch.full((len(hot),), t, device=device), c0).float(); v = v.clone(); v[hot] = u + w * (v[hot] - u)
        return v
    with torch.no_grad():
        for k in range(steps): v = vel(z, k / steps); v = vel(z + v * m / (2 * steps), (k + .5) / steps); z = z + v * m / steps
    return [((r * RS + F) * iqr + med)[:, M] for r, (_, med, iqr, F), M in zip(z.cpu().numpy(), P, Ms)]
def delta(net, J, device, steps=STEPS):
    """J = (x, M, T_base, T_ink, pap, seed) -> list of (ink, zero) float values inside M"""
    for x, M, T0, T1, p, s in J: assert not T0[M].any() and (T1[M] > 0).any(), 'the spot is not blank, or there is no ink to paint'
    a = [[q[i] for q in J] for i in range(6)]; ink = gen(net, a[0], a[1], a[3], a[5], a[4], device, steps); zero = gen(net, a[0], a[1], a[2], a[5], a[4], device, steps); assert all(np.isfinite(v).all() for v in ink + zero), 'not finite'; return list(zip(ink, zero))
def pack16(d): assert np.abs(d).max() < 255.9, 'delta out of range'; return np.rint(d * SCALE).astype(np.int16)

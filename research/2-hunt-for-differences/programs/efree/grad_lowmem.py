"""lab bench EDIT-FREE, amendment A1: the same (ii) as efree.py grad, in less memory. The first launch peaked at 6.0 GB (rule: <= 4 GB) and was stopped
before any reader was saved. Checkpointing the stem alone did not help (5.1 GB: the 2D body's backward on large crops dominates). So the outline's box is
cut into 32 px blocks of the crop's own grid; each block's share of the same objective (its outline px, divided by ALL the outline's px) is back-propagated
on a sub-crop of the same crop, aligned to its grid (the body's pooling makes maps depend on the origin mod 32), reaching 96 px around the block (<= 224 px);
the gradients are summed into the full crop (box + 72 px). Exact: the body is local within 64 px (memtest: max |d| vs the plain gradient). efree.py is unchanged
(13cf7d7a); this file replaces only efree.grad_at.
"""
import sys, os, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import efree as E, numpy as np
def grad_at_ck(m, V, st, S, sb, p, k, torch):
    import torch.nn.functional as F, torch.utils.checkpoint as CK
    FI = E.FI; H = V.shape[1]; y0, x0 = max(0, p[0] - E.MARG), max(0, p[1] - E.MARG); y1, x1 = min(H, p[0] + k.shape[0] + E.MARG), min(H, p[1] + k.shape[1] + E.MARG)
    y1 = min(H, y0 + -(-(y1 - y0) // 32) * 32); y0 = y1 - -(-(y1 - y0) // 32) * 32 if (y1 - y0) % 32 else y0; x1 = min(H, x0 + -(-(x1 - x0) // 32) * 32); x0 = x1 - -(-(x1 - x0) // 32) * 32 if (x1 - x0) % 32 else x0
    Kc = np.zeros((y1 - y0, x1 - x0), bool); Kc[p[0] - y0:p[0] - y0 + k.shape[0], p[1] - x0:p[1] - x0 + k.shape[1]] = k
    raw = torch.tensor(np.asarray(V[:, y0:y1, x0:x1], np.float32), requires_grad=True); f = m.stem.features
    def stem(raw_):
        x = ((raw_ - st[0]) / st[1])[None, None]; h = F.leaky_relu(FI._in(f[3](F.leaky_relu(FI._in(f[0](x), *S[0], f[1]), .01)), *S[1], f[4]), .01); wt = torch.softmax(m.stem.attention_logits(h).float(), 2); return torch.cat([(h * wt).sum(2), h.amax(2)], 1)
    g = CK.checkpoint(stem, raw, use_reentrant=False); mp = torch.sigmoid(m.body(g))[0]; r = int(np.ceil(4 * 1.5)); ker = np.exp(-np.arange(-r, r + 1) ** 2 / (2 * 1.5 ** 2)); ker = torch.tensor(ker / ker.sum(), dtype=torch.float32)
    sm = F.conv2d(F.pad(mp[None, None], (r, r, r, r), mode='reflect'), ker.view(1, 1, 1, -1)); sm = F.conv2d(sm, ker.view(1, 1, -1, 1))[0, 0]
    Kt = torch.from_numpy(Kc); v = sm[Kt].detach().numpy(); sbs = sb[np.linspace(0, len(sb) - 1, 20000).astype(int)]; dens = np.exp(-((v[:, None] - sbs[None]) / .01) ** 2 / 2).mean(1) / (.01 * np.sqrt(2 * np.pi))
    (sm[Kt] * torch.from_numpy(dens.astype(np.float32))).mean().backward(); return raw.grad.numpy().astype(np.float64), Kc, (y0, x0), float(np.mean(v))
CH, MB = 32, 72                                            # block and margin: multiples of 8 (the body pools 3 times: maps depend on the origin mod 8); MB = 72 (the body's 64 + the smoothing's 6 + the stem's 2)
def crop_grad(m, V, st, S, sb, box, Kc, NK, torch):
    """the gradient, on the crop box = (y0, y1, x0, x1), of (1 / NK) x the sum over Kc's px of the density-weighted smoothed map (the stem recomputed in backward)"""
    import torch.nn.functional as F, torch.utils.checkpoint as CK
    FI = E.FI; y0, y1, x0, x1 = box; raw = torch.tensor(np.asarray(V[:, y0:y1, x0:x1], np.float32), requires_grad=True); f = m.stem.features
    def stem(raw_):
        x = ((raw_ - st[0]) / st[1])[None, None]; h = F.leaky_relu(FI._in(f[3](F.leaky_relu(FI._in(f[0](x), *S[0], f[1]), .01)), *S[1], f[4]), .01); wt = torch.softmax(m.stem.attention_logits(h).float(), 2); return torch.cat([(h * wt).sum(2), h.amax(2)], 1)
    g = CK.checkpoint(stem, raw, use_reentrant=False); mp = torch.sigmoid(m.body(g))[0]; r = int(np.ceil(4 * 1.5)); ker = np.exp(-np.arange(-r, r + 1) ** 2 / (2 * 1.5 ** 2)); ker = torch.tensor(ker / ker.sum(), dtype=torch.float32)
    sm = F.conv2d(F.pad(mp[None, None], (r, r, r, r), mode='reflect'), ker.view(1, 1, 1, -1)); sm = F.conv2d(sm, ker.view(1, 1, -1, 1))[0, 0]
    Kt = torch.from_numpy(Kc); v = sm[Kt].detach().numpy(); sbs = sb[np.linspace(0, len(sb) - 1, 20000).astype(int)]; dens = np.exp(-((v[:, None] - sbs[None]) / .01) ** 2 / 2).mean(1) / (.01 * np.sqrt(2 * np.pi))
    ((sm[Kt] * torch.from_numpy(dens.astype(np.float32))).sum() / NK).backward(); return raw.grad.numpy().astype(np.float64), v
def grad_at_chunked(m, V, st, S, sb, p, k, torch):
    """= efree.grad_at: the same crop (box + 72 px, sides x 32) and objective; the outline's box is cut into chunks of <= CH px, and each chunk's share is
    back-propagated on a sub-crop of that crop that lies on the crop's own 32 px grid (the body's pooling makes maps depend on the crop's origin mod 32)
    and reaches >= 72 px beyond the chunk; the gradients are summed"""
    H = V.shape[1]; y0, x0 = max(0, p[0] - E.MARG), max(0, p[1] - E.MARG); y1, x1 = min(H, p[0] + k.shape[0] + E.MARG), min(H, p[1] + k.shape[1] + E.MARG)
    y1 = min(H, y0 + -(-(y1 - y0) // 32) * 32); y0 = y1 - -(-(y1 - y0) // 32) * 32 if (y1 - y0) % 32 else y0; x1 = min(H, x0 + -(-(x1 - x0) // 32) * 32); x0 = x1 - -(-(x1 - x0) // 32) * 32 if (x1 - x0) % 32 else x0
    Kc = np.zeros((y1 - y0, x1 - x0), bool); Kc[p[0] - y0:p[0] - y0 + k.shape[0], p[1] - x0:p[1] - x0 + k.shape[1]] = k; G = np.zeros((V.shape[0],) + Kc.shape); NK = int(k.sum()); vs = []
    for a0 in range(0, Kc.shape[0], CH):                   # 32 px blocks of the crop's own grid; each block's outline px on a sub-crop reaching MB px around the block
        for b0 in range(0, Kc.shape[1], CH):
            kc = np.zeros_like(Kc); kc[a0:a0 + CH, b0:b0 + CH] = Kc[a0:a0 + CH, b0:b0 + CH]
            if not kc.any(): continue
            s0, s1, t0, t1 = max(0, a0 - MB), min(Kc.shape[0], a0 + CH + MB), max(0, b0 - MB), min(Kc.shape[1], b0 + CH + MB)
            g, v = crop_grad(m, V, st, S, sb, (y0 + s0, y0 + s1, x0 + t0, x0 + t1), kc[s0:s1, t0:t1], NK, torch); G[:, s0:s1, t0:t1] += g; vs.append(v)
    return G, Kc, (y0, x0), float(np.concatenate(vs).mean())
def prep(a):
    """A2: per reader of EF_READERS and window of the letters, the untouched window's statistics S and blank reference sb (E.wpass, as score computes them) -> OUT/cache"""
    px, a2, torch = E.frozen(); E.pins(); P = E.cg5.Pack(E.PACK, 0, 'train'); z, K = E.load_props(a); nms, load = E.readers(px, a2, torch); rd = [f'T3__RP__1B__s{x}' for x in os.environ['EF_READERS'].split(',')]
    D_ = type('D', (), dict(V=staticmethod(lambda nm: P.sv[P.names.index(nm)]), P=staticmethod(lambda nm: P.pap[P.names.index(nm)]))); os.makedirs(f'{a.out}/cache', exist_ok=True); t = time.time()
    for nm in [n for n in nms if n in rd]:
        m = load(nm)
        for w in sorted(set(z['w'].tolist())):
            f = f'{a.out}/cache/EFW__{nm}__{w}.npz'
            if os.path.exists(f): continue
            st = px.norm_stats(D_, [P.names[w]], {})[0]; V, S, G, mp, sb = E.wpass(px, m, P, w, st, torch); del G, mp
            np.savez(f + '.tmp.npz', mu=np.stack([x[0].numpy() for x in S]), var=np.stack([x[1].numpy() for x in S]), sb=sb, st=np.array(st)); os.replace(f + '.tmp.npz', f)
        print(f'prep {nm}: {time.time() - t:.0f} s; peak {E.YC.foot()}', flush=True)
def wpass_cached(px, m, P, w, st, torch):
    """A2: the window's S and sb from prep's cache (the reader is the one loaded last: grad loads one reader at a time); no window pass in this process"""
    f = f'{CACHE}/EFW__{CUR[0]}__{w}.npz'; c = np.load(f); np.allclose(c['st'], st) or E.stop('cache of another normalisation')
    S = [(torch.from_numpy(c['mu'][k]), torch.from_numpy(c['var'][k])) for k in (0, 1)]; return np.asarray(P.sv[w]), S, None, None, c['sb']
CUR, CACHE = [None], None
def memtest(a):
    px, a2, torch = E.frozen(); E.pins(); P = E.cg5.Pack(E.PACK, 1, 'train'); J = np.load(f'{E.LB}/judge/items/ITEMS.npz'); nms, load = E.readers(px, a2, torch); m = load(nms[0])
    w = E.P_ = P.names.index(str(J['w'][0])); D_ = type('D', (), dict(V=staticmethod(lambda nm: P.sv[P.names.index(nm)]), P=staticmethod(lambda nm: P.pap[P.names.index(nm)]))); st = E.px_ = px.norm_stats(D_, [P.names[w]], {})[0]
    V, S, G, mp, sb = E.wpass(px, m, P, w, st, torch); del G, mp; z = np.load(f'{a.out}/EF_PROPS.npz', allow_pickle=True); big = tuple(int(x) for x in z['kshape'].max(0))   # the largest letter box (shape only)
    yy, xx = np.mgrid[:big[0], :big[1]]; k = (np.abs(yy - big[0] // 2) < 6) | (np.abs(xx - big[1] // 2) < 6); p = (100, 100)
    t = time.time(); g1 = grad_at_chunked(m, V, st, S, sb, p, k, torch)[0]; t1 = time.time() - t; pk1 = E.YC.foot(); g0 = E.grad_at(m, V, st, S, sb, p, k, torch)[0]
    print(f'made-up outline of the largest letter box {big} at {p}: chunked gradient vs plain max |d| {np.abs(g1 - g0).max():.2e} (scale {np.abs(g0).max():.2e}; must be < 1e-3 of it); {t1:.1f} s; peak after the chunked one {pk1}; after the plain one {E.YC.foot()}', flush=True)
    np.abs(g1 - g0).max() < 1e-3 * np.abs(g0).max() or E.stop('chunked != plain')
if __name__ == '__main__':
    import argparse; q = argparse.ArgumentParser(); q.add_argument('cmd', choices=['grad', 'memtest', 'prep']); q.add_argument('out'); a = q.parse_args()
    if a.cmd == 'grad':
        E.grad_at = grad_at_chunked; E.N2 = 200; rd = [f'T3__RP__1B__s{x}' for x in os.environ['EF_READERS'].split(',')]; R0 = E.readers   # A1: N2 = 200; the readers split over two processes
        def readers_(px, a2, torch):
            nl, ld = R0(px, a2, torch)
            def ld_(n): CUR[0] = n; return ld(n)                                                     # A2: which reader's cache wpass_cached reads
            return [n for n in nl if n in rd], ld_
        E.readers = readers_; globals()['CACHE'] = f'{a.out}/cache'; E.wpass = wpass_cached; E.grad(a)
    elif a.cmd == 'prep': prep(a)
    else: memtest(a)

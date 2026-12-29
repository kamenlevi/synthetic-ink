"""
1 the base net learns bare papyrus from its surroundings, on bare sites only; 2 shift and gains are solved from ink minus bare residuals; 3 'ctx' = the shift's linear link to the surrounding depth profile, kept only by the filed rule; 4 u's covariance.
placebo = the second bare site is given the ink label (then the only bare site is the first)."""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from lst import *; from prep import donors
BIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'big')
def load(side):
    M = {k: v for k, v in np.load(f'{BIG}/M_{side}.npz').items()}; ok = {r['window'] for r in donors(side)}; assert set(M['win'].tolist()) <= ok, 'REFUSED: window not listed'
    M['sd'] = np.stack([sdist(k) for k in M['K']]).astype(np.float32); return np.load(f'{BIG}/X_{side}.npy', mmap_mode='r'), M
def folds(place, seed=850100, k=3):
    """-> fold per letter: whole places, dealt largest first to the fold with the fewest letters, order of ties by seed"""
    u, n = np.unique(place, return_counts=True); g = np.random.default_rng(seed); o = np.lexsort((g.random(len(u)), -n)); s = np.zeros(k); f = {}
    for i in o: j = int(np.argmin(s)); f[u[i]] = j; s[j] += n[i]
    return np.array([f[p] for p in place])
def get(X, M, i, site):
    i = np.asarray(i); x8 = torch.from_numpy(np.stack([X[a, b] for a, b in zip(i, site)])); st = torch.from_numpy(M['st'][i]); return (x8.float() - st[:, 0, None, None, None]) / st[:, 1, None, None, None], x8, torch.from_numpy(np.stack([M['hide'][a].any(0) for a in i])), torch.from_numpy(M['sd'][i]), torch.from_numpy(M['ok'][i]), st
def ringprof(x, hide, sd):
    """the surrounding papyrus's depth profile: mean per layer over open px 12-24 px outside the outline (B,17)"""
    m = ((sd >= 12) & (sd <= 24) & ~hide)[:, None].float(); return (x * m).sum((2, 3)) / m.sum((2, 3)).clamp(min=1)
def solve(net, X, M, ids, sites, d=None):
    """residuals of `sites` against the base, over the edge table -> shift table (17,10), then (with d) mean squared coarse / fine residuals per knot, letter means over K and ring profiles"""
    H = len(KN); A = torch.zeros(NL, H, H); b = torch.zeros(NL, H); v = torch.zeros(2, NL, H); vn = torch.zeros(NL, H); mean, ring = [], []
    with torch.no_grad():
        for s_ in sites:
            for a in range(0, len(ids), 8):
                x, _, h, sd, ok, _ = get(X, M, ids[a:a + 8], [s_] * len(ids[a:a + 8])); o = net(x, h, sd); c = blur(x); hs = hats(sd) * taper(sd)[:, None]; q = torch.exp(-2 * o[1].clamp(-5, 3)) * ok[:, None]; r = c - o[0]
                if d is None: A += torch.einsum('blhw,bkhw,bjhw->lkj', q, hs, hs); b += torch.einsum('blhw,bkhw->lk', q * r, hs)
                else:
                    r2 = r - torch.einsum('lk,bkhw->blhw', d, hs); hh = hats(sd); v[0] += torch.einsum('blhw,bkhw->lk', q * r2 ** 2, hh); v[1] += torch.einsum('blhw,bkhw->lk', torch.exp(-2 * o[2].clamp(-5, 3)) * ok[:, None] * (x - c) ** 2, hh); vn += torch.einsum('bhw,bkhw->k', ok.float(), hh)[None]
                    K = (sd <= 0)[:, None].float(); mean.append(((r2 * K).sum((2, 3)) / K.sum((2, 3))).numpy()); ring.append(ringprof(x, h, sd).numpy())
    if d is None: return torch.linalg.solve(A + 1e-3 * torch.eye(H) * A.diagonal(dim1=1, dim2=2).mean(1)[:, None, None], b[..., None])[..., 0]
    return v / vn.clamp(min=1), np.concatenate(mean), np.concatenate(ring)
def ols(P, E): Q = np.c_[np.ones(len(P)), P]; return np.linalg.lstsq(Q, E, rcond=None)[0][1:]          # slopes (3,17)
def main(side, fold, mode, out, steps=400):
    steps = int(steps); t0 = time.time(); X, M = load(side); fd = folds(M['place']); tr = np.arange(len(fd)) if fold == 'all' else np.flatnonzero(fd != int(fold)); f_ = 9 if fold == 'all' else int(fold); g = np.random.default_rng([850200, f_, mode == 'placebo']); torch.manual_seed(850300 + f_); inkS, bareS = (2, (1,)) if mode == 'placebo' else (0, (1, 2)); B = 10
    net = Painter(); opt = torch.optim.AdamW([p for k, p in net.named_parameters() if k != 'tab' and not k.startswith('ctx')], lr=2e-3, weight_decay=1e-2); sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: min(1, (k + 1) / 30) * (.5 * (1 + np.cos(np.pi * k / steps)) * .95 + .05)); L = []
    for k in range(steps):
        i = g.choice(tr, B, replace=False); x, _, h, sd, ok, _ = get(X, M, i, [int(bareS[g.integers(len(bareS))]) for _ in i])
        for ax in (-1, -2):
            if g.random() < .5: x, h, sd, ok = x.flip(ax), h.flip(ax), sd.flip(ax), ok.flip(ax)
        o = net(x, h, sd); l = nll(x, sd, ok, o, torch.zeros(B), o[3]).mean(); opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(), 5.); opt.step(); sch.step(); L.append(l.item())
        if k % 100 == 99: print(k + 1, f'base misfit {np.mean(L[-50:]):.4f}, {time.time() - t0:.0f} s', flush=True)
    d1, d0 = solve(net, X, M, tr, (inkS,)), solve(net, X, M, tr, bareS); (v1, e1, r1), (v0, e0, r0) = solve(net, X, M, tr, (inkS,), d1), solve(net, X, M, tr, bareS, d0); gain = (.5 * torch.log(v1 / v0)).clamp(-1, 1)
    with torch.no_grad(): net.tab.copy_(torch.stack([d1 - d0, gain[1], gain[0]]))
    mu = r0.mean(0); V = np.linalg.svd(r0 - mu, full_matrices=False)[2][:3]; pc = lambda r: (r - mu) @ V.T; P1, P0 = pc(r1), pc(r0); s0 = np.tile(tr, len(bareS)); inner = dict(zip(np.unique(M['place'][tr]), [0] * 999)); fi = folds(M['place'][tr], 850250, 5); f0 = np.tile(fi, len(bareS)); err = np.zeros(len(tr))
    for q in range(5): S = ols(P1[fi != q], e1[fi != q]) - ols(P0[f0 != q], e0[f0 != q]); S0 = ols(P0[f0 != q], e0[f0 != q]); a = fi == q; base = e1[a] - P1[a] @ S0; err[a] = ((base - P1[a] @ S) ** 2).sum(1) - (base ** 2).sum(1)
    pe = np.array([err[M['place'][tr] == p].mean() for p in np.unique(M['place'][tr])]); gain_ctx, se = float(pe.mean()), float(pe.std(ddof=1) / np.sqrt(len(pe))); kind = 'ctx' if gain_ctx < -se else 'const'; S = ols(P1, e1) - ols(P0, e0) if kind == 'ctx' else np.zeros((3, 17))
    mi, mb, sh = [], [], []; km = lambda q, K: ((q * K).sum((2, 3)) / K.sum((2, 3))).numpy()
    for a in range(0, len(tr), 8):
        i = tr[a:a + 8]; x, _, h, sd, _, _ = get(X, M, i, [inkS] * len(i)); K = (sd <= 0)[:, None].float(); mi.append(km(x, K)); x, _, h, sd, _, _ = get(X, M, i, [1] * len(i)); y = paint(net, x, h, sd, 'const', u=torch.from_numpy((pc(ringprof(x, h, sd).numpy()) @ S).astype(np.float32))); mb.append(km(y, K)); sh.append(km(y - x, K))
    mi, mb, sh = map(np.concatenate, (mi, mb, sh)); D = np.cov(mi.T) - np.cov(mb.T); w, Q = np.linalg.eigh(D); U = Q * np.sqrt(np.clip(w, 0, None)); avg = sh.mean(0); l4 = int(np.argmax([avg[z:z + 4].sum() for z in range(14)]))
    torch.save(dict(net=net.state_dict(), kind=kind, step=steps, U=U, S=S, V=V, mu=mu, layers=[l4, l4 + 4], shift=avg, ctx=[gain_ctx, se], side=side, fold=fold, mode=mode, train=tr), out); R = lambda v: [round(float(q), 3) for q in v]
    print('SAVED', out, 'kind', kind, f'(ctx error change {gain_ctx:+.4f}, se {se:.4f})', 'layers', l4, l4 + 3, '\n shift ', R(avg), '\n plain letter - bare', R((mi.mean(0) - (mb - sh).mean(0))), '\n gain fine', R(torch.exp(net.tab[1, :, :4]).mean(1)), '\n gain coarse', R(torch.exp(net.tab[2, :, :4]).mean(1)), '\n u sd', R(np.sqrt((U ** 2).sum(1))), f'\n {time.time() - t0:.0f} s', flush=True)
def extra(G, x, h, sd):
    """the ctx part of the shift for a host (B,17)"""
    return torch.from_numpy(((ringprof(x, h, sd).numpy() - G['mu']) @ G['V'].T @ G['S']).astype(np.float32))
if __name__ == '__main__': main(*sys.argv[1:])

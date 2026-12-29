"""the painter lab's re-implementation of lab realism2's fixed critic recipe (PF0_REALISM2 sec. 4; critic.py 1047cfba read as text, never imported or run). PF0_LEARNED_INK sec. 3 / 4.
Same network (Conv1x1 L+2->8, ReLU, Conv3x3, ReLU, Conv3x3 dil 2, ReLU, Conv1x1 8->1; input zeroed outside S; site score = mean of the map over S), same paired loss softplus(-(f(A) - f(B))),
same AdamW / batch / epochs / patience, same independent h / v flips, same folds by place (greedy by count, ties by name), same inner fold (every 5th training place by name), same seeds
(torch seed 1000 * seed + fold, deterministic algorithms), same correctness (f(A) > f(B), 1/2 at a tie). Written so that critic.py's state_dicts load unchanged (the numeric bridge, (159) / the checker (B)).
numpy + torch only."""
import numpy as np, torch, torch.nn as nn
RECIPE = dict(crop=80, width=8, lr=2e-3, wd=1e-2, batch=32, max_epochs=20, patience=4, folds=5, inner_every=5, seeds=(0, 1, 2, 3, 4), flips=True, threads=4, scale=.2)
def norm(x, cz, scale=.2):
    """raw CT values (..., L, h, w) and per-layer constants cz (L,) -> v = (log(1 + x) - cz) / scale (numpy or torch)"""
    if isinstance(x, torch.Tensor): return (torch.log1p(x) - torch.as_tensor(cz, dtype=x.dtype, device=x.device)[:, None, None]) / scale
    return ((np.log1p(np.asarray(x, np.float64)) - np.asarray(cz)[:, None, None]) / scale).astype(np.float32)
class Net(nn.Module):
    def __init__(self, L, width=8):
        super().__init__(); w = width
        self.body = nn.Sequential(nn.Conv2d(L + 2, w, 1), nn.ReLU(), nn.Conv2d(w, w, 3, padding=1), nn.ReLU(), nn.Conv2d(w, w, 3, padding=2, dilation=2), nn.ReLU(), nn.Conv2d(w, 1, 1))
    def forward(self, X, M, S):
        m = self.body(torch.cat([X * S[:, None], M[:, None], S[:, None]], 1))[:, 0]; return (m * S).sum((1, 2)) / S.sum((1, 2)).clamp(min=1.)
def T(a): return torch.from_numpy(np.ascontiguousarray(a, np.float32))
def flip(X, M, S, g):
    fh = g.random(len(X)) < .5; fv = g.random(len(X)) < .5; X, M, S = X.copy(), M.copy(), S.copy()
    for f_, ax in ((fh, -1), (fv, -2)): X[f_] = np.flip(X[f_], ax); M[f_] = np.flip(M[f_], ax); S[f_] = np.flip(S[f_], ax)
    return X, M, S
def scores(net, X, M, S, idx, bs=64):
    out = np.empty(len(idx)); net.eval()
    with torch.no_grad():
        for i in range(0, len(idx), bs): j = idx[i:i + bs]; out[i:i + bs] = net(T(X[j]), T(M[j]), T(S[j])).numpy()
    return out
def fit(XA, XB, M, S, tr, va, seed, R):
    torch.set_num_threads(R['threads']); torch.use_deterministic_algorithms(True); torch.manual_seed(seed); net = Net(XA.shape[1], R['width']); g = np.random.default_rng(seed)
    opt = torch.optim.AdamW(net.parameters(), R['lr'], weight_decay=R['wd']); best, bstate, bad, be, ep = np.inf, None, 0, 0, 0
    for ep in range(1, R['max_epochs'] + 1):
        net.train(); order = g.permutation(tr)
        for i in range(0, len(order), R['batch']):
            j = np.sort(order[i:i + R['batch']]); a, ma, sa = XA[j].astype(np.float32), M[j], S[j]; b, mb, sb = XB[j].astype(np.float32), M[j], S[j]
            if R['flips']: a, ma, sa = flip(a, ma, sa, g); b, mb, sb = flip(b, mb, sb, g)
            d = net(T(a), T(ma), T(sa)) - net(T(b), T(mb), T(sb)); loss = nn.functional.softplus(-d).mean(); opt.zero_grad(); loss.backward(); opt.step()
        dv = scores(net, XA, M, S, va) - scores(net, XB, M, S, va); vl = float(np.logaddexp(0, -dv).mean())
        if vl < best - 1e-6: best, bstate, bad, be = vl, {k: v.detach().clone() for k, v in net.state_dict().items()}, 0, ep
        else:
            bad += 1
            if bad >= R['patience']: break
    return bstate, ep, be
def folds_by_place(place, k):
    u, c = np.unique(place, return_counts=True); order = sorted(range(len(u)), key=lambda i: (-c[i], u[i])); load = np.zeros(k, int); f = {}
    for i in order: j = int(np.argmin(load)); f[u[i]] = j; load[j] += c[i]
    return np.array([f[p] for p in place])
def inner_val(place, tr, every):
    up = sorted(set(place[tr].tolist())); vp = set(up[::every]); m = np.array([place[i] in vp for i in tr]); return tr[~m], tr[m]
def margins_state(state, XA, XB, M, S, idx, R):
    net = Net(XA.shape[1], R['width']); net.load_state_dict(state); return scores(net, XA, M, S, idx) - scores(net, XB, M, S, idx)
def crossval(XA, XB, M, S, place, R=RECIPE, seeds=None, log=None):
    """-> dict(correct (n, seeds), margin, fold, states, epochs); held-out by place folds"""
    seeds = R['seeds'] if seeds is None else seeds; n = len(XA); fold = folds_by_place(place, R['folds']); C = np.full((n, len(seeds)), np.nan); G = np.full((n, len(seeds)), np.nan); ST, EP = {}, {}
    for fo in range(R['folds']):
        te = np.flatnonzero(fold == fo); tr0 = np.flatnonzero(fold != fo); tr, va = inner_val(place, tr0, R['inner_every'])
        for si, sd in enumerate(seeds):
            st, ep, be = fit(XA, XB, M, S, tr, va, 1000 * sd + fo, R); ST[(fo, sd)] = st; EP[(fo, sd)] = (ep, be)
            d = margins_state(st, XA, XB, M, S, te, R); G[te, si] = d; C[te, si] = (d > 0) + .5 * (d == 0)
        log and log(f'      fold {fo}: {len(te)} test / {len(tr)} train / {len(va)} stop letters; held-out acc {np.nanmean(C[te]):.3f}')
    return dict(correct=C, margin=G, fold=fold, states=ST, epochs=EP)
def boot(vals, place, nb=20000, seed=59, q=(.5, 99.5)):
    """cluster bootstrap by place of the letter mean (letters weighted equally): point, lo, hi"""
    vals = np.asarray(vals, float); k = np.isfinite(vals); vals, place = vals[k], np.asarray(place)[k]; u, g = np.unique(place, return_inverse=True); s = np.bincount(g, vals, len(u)); c = np.bincount(g, minlength=len(u))
    rng = np.random.default_rng(seed); W = rng.multinomial(len(u), np.ones(len(u)) / len(u), nb); B = (W @ s) / np.maximum(W @ c, 1)
    lo, hi = np.percentile(B, q); return float(s.sum() / c.sum()), float(lo), float(hi), int(len(u)), int(k.sum())

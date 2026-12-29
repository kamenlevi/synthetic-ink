"""argus3 probe features (obs_v5d's 12, mask-free) on 256 contexts, batched on a device. Net = the painter lab a3k0 (frozen)."""
import sys; sys.path.insert(0, 'LABS/TUNERS/code')
from common import *; import torch, torch.nn.functional as F
A3 = load_mod('a3k0_frozen', f'{FAC}/code/a3k0.py'); assert md5f(f'{FAC}/code/a3k0.py') == '333a2254d191213c7571f52c40050e67'
def norm_t(x):   # (N, 17, H, W) float -> a3k0.norm per sample
    N = len(x); f = x.reshape(N, -1); s, _ = f.sort(1); n = s.shape[1]
    def q(v, p): k = p * (n - 1); i = int(k); return v[:, i] + (v[:, min(i + 1, n - 1)] - v[:, i]) * (k - i)
    lo, hi = q(s, .01), q(s, .99); c = torch.minimum(torch.maximum(f, lo[:, None]), hi[:, None]); med = q(torch.minimum(torch.maximum(s, lo[:, None]), hi[:, None]), .5)
    mad = q((c - med[:, None]).abs().sort(1)[0], .5) * 1.4826; return ((c - med[:, None]) / mad.clamp(min=1e-6)[:, None]).reshape(x.shape)
_g = torch.exp(-torch.arange(-6, 7).float() ** 2 / 4.5); _g = _g / _g.sum()
LASTP = []   # central 128 px of the last a3feat call's maps, in the MASK frame (map(y, x) <-> mask(y + 8, x + 8))
@torch.no_grad()
def a3feat(x, bs=16):   # x (N, 28, 256, 256)
    out = []; LASTP.clear()
    for i in range(0, len(x), bs):
        P = torch.sigmoid(A3.fwd(norm_t(x[i:i + bs, 6:23].float())[:, None])[:, :1].float()); LASTP.append(P[:, 0, 56:184, 56:184].cpu()); k = _g.to(P.device); Pb = F.conv2d(F.conv2d(F.pad(P, (6, 6, 6, 6), mode='reflect'), k[None, None, None]), k[None, None, :, None]); f = []
        for M in (P, Pb):
            a = M[:, 0, 112:144, 112:144].flatten(1); b = M[:, 0, 96:160, 96:160].flatten(1); sa, sb = a.sort(1)[0], b.sort(1)[0]
            def q(s, p): k_ = p * (s.shape[1] - 1); j = int(k_); return s[:, j] + (s[:, j + 1] - s[:, j]) * (k_ - j)
            f += [a.mean(1), a.amax(1), q(sa, .9), q(sa, .75), b.mean(1), q(sb, .9)]
        out.append(torch.stack(f, 1).cpu())
    return torch.cat(out).numpy()
def fit_lr(X, w, y, lam, iters=50):
    mu, sd = X.mean(0), X.std(0) + 1e-9; Z = np.c_[(X - mu) / sd, np.ones(len(X))]; b = np.zeros(Z.shape[1]); R = np.r_[np.full(X.shape[1], lam), 0]; w = w / w.sum()
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(Z @ b, -30, 30))); g = Z.T @ (w * (p - y)) + R * b; H = (Z * (w * p * (1 - p))[:, None]).T @ Z + np.diag(R + 1e-9); s = np.linalg.solve(H, g); b -= s
        if np.abs(s).max() < 1e-8: break
    return lambda Q: np.c_[(Q - mu) / sd, np.ones(len(Q))] @ b
from scipy.stats import rankdata
def auc(p, n): r = rankdata(np.r_[p, n]); return (r[:len(p)].sum() - len(p) * (len(p) + 1) / 2) / (len(p) * len(n))
def folds(SG, seed=0): s = sorted(set(SG)); random.Random(f'TUNERS-fold|{seed}').shuffle(s); return np.array([s.index(g) % 2 for g in SG])
def xfit(Fp, Fn, SG, ST, fo):
    """pos / neg (n, f) paired crops; class- and bin-balanced LR per fold; returns out-of-fold scores."""
    sp, sn = np.zeros(len(Fp)), np.zeros(len(Fn)); w = np.array([1 / (ST == s).sum() for s in ST]); lam = 1. / len(Fp)
    for f in (0, 1):
        tr, te = fo != f, fo == f; m = fit_lr(np.r_[Fp[tr], Fn[tr]], np.r_[w[tr], w[tr]], np.r_[np.ones(tr.sum()), np.zeros(tr.sum())], lam); sp[te] = m(Fp[te]); sn[te] = m(Fn[te])
    return sp, sn
def bauc(sp, sn, SG, n=400, seed=0):
    segs = sorted(set(SG)); ix = [np.nonzero(SG == s)[0] for s in segs]; r = np.random.default_rng(seed); v = []
    for _ in range(n): q = np.concatenate([ix[i] for i in r.integers(len(segs), size=len(segs))]); v.append(auc(sp[q], sn[q]))
    return round(float(auc(sp, sn)), 3), np.round(np.percentile(v, [2.5, 97.5]), 2).tolist()

"""lab learned4 lin.py: the linear start of the painter. From the teaching letters alone: for ink and for bare papyrus the exactly solved best guess of a px's 17 clean layers from the noisy (2B+1)^2 px round it in all layers, at 29 noise levels; between them the weights are interpolated. Inside the outline the switch's own table is used, in the 6 px rim round it always bare papyrus' table. The network then only learns what these tables miss."""
import numpy as np, torch, torch.nn.functional as F; GRID = np.linspace(-8., 6., 29); al = lambda l: (1 / np.sqrt(1 + np.exp(-l)), 1 / np.sqrt(1 + np.exp(l)))
def moments(crops, B, thin=1):
    """crops: [(x (17, H, W) in the painter's units, sd (H, W))]; px inside the outline, every letter counts the same. -> mean, covariance of the (2B+1)^2 x 17 numbers"""
    P = 17 * (2 * B + 1) ** 2; S = np.zeros((P + 1, P + 1)); m = max(B, 2)
    for x, sd in crops:
        k = np.argwhere(sd[m:-m, m:-m] <= 0)[::thin] + m
        if len(k): z = np.concatenate([x[:, k[:, 0] + y, k[:, 1] + u].T for y in range(-B, B + 1) for u in range(-B, B + 1)] + [np.ones((len(k), 1), np.float32)], 1).astype(np.float32); S += z.T @ z / len(k)
    S /= S[-1, -1]; M = S[-1, :-1]; return M, S[:-1, :-1] - np.outer(M, M)
def table(M, C, B):
    """-> kernels (29, 17, 17, 2B+1, 2B+1) and constants (29, 17)"""
    P, k = len(M), 2 * B + 1; c = np.arange(17) + (k * k // 2) * 17; W, b = [], []
    for l in GRID: a, s = al(l); w = np.linalg.solve(a * a * C + s * s * np.eye(P), a * C[:, c]); W.append(w.T.reshape(17, k, k, 17).transpose(0, 3, 1, 2)); b.append(M[c] - a * M @ w)
    return np.stack(W).astype(np.float32), np.stack(b).astype(np.float32)
def tables(ink, bare, B, thin=1): T = [table(*moments(c, B, thin), B) for c in (bare, ink)]; return dict(W=torch.from_numpy(np.stack([t[0] for t in T])), b=torch.from_numpy(np.stack([t[1] for t in T])))
def x0(T, xt, K, ink, lam):
    """xt (n, 17, H, W): a x + s e EVERYWHERE; K outline; ink, lam (n,). T's W (2, 29, 17, 17, k, k) or, with one table a sample, (n, 2, 29, ...)"""
    n = len(xt); u = ((lam + 8.) * 2).clamp(0, 27.9999); i = u.long(); f = (u - i)[:, None]; j = torch.arange(n, device=xt.device); out = []
    for c in (ink.long(), torch.zeros_like(i)):
        g = (lambda v, q: v[j, c, q]) if T['W'].dim() == 7 else (lambda v, q: v[c, q]); W = g(T['W'], i) * (1 - f)[..., None, None, None] + g(T['W'], i + 1) * f[..., None, None, None]; b = g(T['b'], i) * (1 - f) + g(T['b'], i + 1) * f
        k = W.shape[-1]; out.append(F.conv2d(F.pad(xt, (k // 2,) * 4, mode='replicate').flatten(0, 1)[None], W.flatten(0, 1), groups=n)[0].view(xt.shape) + b[:, :, None, None])
    return torch.where(K[:, None] > 0, out[0], out[1])
def v(T, xt, K, ink, lam): a, s = torch.sigmoid(lam).sqrt()[:, None, None, None], torch.sigmoid(-lam).sqrt()[:, None, None, None]; return (a * xt - x0(T, xt, K, ink, lam)) / s
if __name__ == '__main__':
    g = np.random.default_rng(1); B = 2; A = g.standard_normal((17, 17)) * .3 + np.eye(17); mk = lambda: np.tensordot(A, (lambda z: z + np.roll(z, 1, 1) + .5 * np.roll(z, 1, 2))(g.standard_normal((17, 40, 40))), 1).astype(np.float32); sd = np.full((40, 40), 9., np.float32); sd[8:32, 8:32] = -1; I = [(mk() + .4, sd) for _ in range(12)]; N = [(mk(), sd) for _ in range(12)]; T = tables(I, N, B); M, C = moments(I, B); worst = 0.
    for l in (-6., -1.25, 0., 3.25, 5.75):          # .25 and .75 lie between two levels: the interpolation's error counts too
        a, s = al(l); w = np.linalg.solve(a * a * C + s * s * np.eye(425), a * C[:, 204:221]); xt = mk(); q = x0(T, torch.from_numpy(xt)[None], torch.from_numpy((sd <= 0).astype(np.float32))[None], torch.ones(1), torch.tensor([l]))[0].numpy(); y, x = 15, 21; z = np.concatenate([xt[:, y + dy, x + dx] for dy in (-2, -1, 0, 1, 2) for dx in (-2, -1, 0, 1, 2)]); e = z @ w + M[204:221] - a * M @ w; worst = max(worst, np.abs(e - q[:, y, x]).max() / np.abs(e).std())
    print('PASS' if worst < .02 else 'FAIL', f'the convolution gives the exactly solved guess, between two levels too: largest difference {worst:.4f} of its spread (bar .02)')

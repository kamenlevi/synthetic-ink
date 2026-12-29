"""real_grain.py (lab scale128): the test page 0e382f48 + amendment 30591c23. REAL public Paris 4 scan, side B clear letters (even places). No network, no training, report-only. `test` = the same code on made-up papyrus with a known answer.
"""
import sys, time, json, warnings, numpy as np, torch; from scipy.ndimage import gaussian_filter; warnings.filterwarnings('ignore'); torch.set_num_threads(1); D = torch.float64; T0 = time.time(); BIG = 'LABS/fine/big'; L, N, LAG, FL, PAD = 17, 128, 3, .05, 16
def study(R, LAG=LAG):
    """bare patches (k,17,128,128) -> mean, layer precision, grain filter 1/(spectrum + floor) on the padded page, share of weak directions"""
    k = R.shape[0]; X = R.permute(1, 0, 2, 3).reshape(L, -1); m = X.mean(1, keepdim=True); C = torch.cov(X); C = C + .02 * C.diagonal().mean() * torch.eye(L, dtype=D); ch = torch.linalg.cholesky(C); Z = torch.linalg.solve_triangular(ch, X - m, upper=False).reshape(L * k, N, N); n = N + 2 * PAD; T = torch.zeros(n, n, dtype=D)
    for a in range(LAG + 1):
        for b in range(-LAG if a else 0, LAG + 1): u, v = (Z[:, a:, b:], Z[:, :N - a, :N - b]) if b >= 0 else (Z[:, a:, :b], Z[:, :N - a, -b:]); T[a, b] = T[-a, -b] = (u * v).mean()
    S = torch.fft.rfft2(T).real.clamp(min=0); return m, torch.cholesky_inverse(ch), 1 / (S + FL * T[0, 0]), T, torch.linalg.eigvalsh(C), S / S.mean()
def grain(x, F): p = torch.nn.functional.pad(x[None], [PAD] * 4, mode='reflect')[0]; return torch.fft.irfft2(torch.fft.rfft2(p) * F, s=p.shape[-2:])[..., PAD:-PAD, PAD:-PAD]
def z_of(x, t, v, m, C, F):
    """strength of outline t (0/1, one piece) with look v in x (17,128,128), even brightness taken out; x already cut to 128; pieces are lists of (y, x, size)"""
    e = torch.einsum('l,lij->ij', C @ v, x - m[:, :, None]); return e if F is None else grain(e[None], F)[0]
def pieces(sd, bad, size, rng, n=4):
    o = []
    for _ in range(60):
        y, x = rng.integers(4, N - size - 4, 2); w, b = sd[y:y + size, x:x + size] <= 0, ~bad[y:y + size, x:x + size]
        if (w & b).mean() >= .2 and (~w & b).mean() >= .2: o.append((int(y), int(x)))
        if len(o) == n: break
    return o
def strength(e, t, y, x, s, F, good):
    """t' P e over its own standard deviation, with an even patch projected out (both under this papyrus)"""
    q = torch.zeros(N, N, dtype=D); q[y:y + s, x:x + s] = t * good; o = torch.zeros(N, N, dtype=D); o[y:y + s, x:x + s] = good; Pq, Po = (q, o) if F is None else (grain(q[None], F)[0] * o, grain(o[None], F)[0] * o); a = (Pq * o).sum() / (Po * o).sum(); r = q - a * o; Pr = Pq - a * Po
    return float((e * r).sum() / (r * Pr).sum().clamp(min=1e-9).sqrt())
def auc(a, b, wa): c = (a[:, None] > b[None]).astype(float) + .5 * (a[:, None] == b[None]); return float((wa[:, None] * wa[None] * c).sum() / wa.sum() ** 2)
def main(X, sd, bad, win, place, per=3):
    rng = np.random.default_rng(893700); seg = np.array([w.split('_')[1] for w in win]); keep = sorted(sum([list(rng.permutation(np.flatnonzero(place == p))[:per]) for p in np.unique(place)], [])); g = lambda i, j: torch.from_numpy(np.asarray(X[i, j])).to(D); dif = np.array([[(np.asarray(X[i, 0, l])[sd[i] <= -1].mean() - np.asarray(X[i, 1, l])[sd[i] <= -1].mean()) if (sd[i] <= -1).any() else np.nan for l in range(L)] for i in keep]); segk = seg[keep]
    print(f'{len(keep)} letters, {len(set(place[keep]))} places, {len(set(segk))} segments; look (letter minus near bare, grey, layers 0-16):', np.round(np.nanmean(dif, 0), 1).tolist(), flush=True); st, ev, ls = [], [], []; rows = {s: [] for s in (32, 16, 8)}; K = {}
    for q, i in enumerate(keep): Rb = torch.stack([g(i, 2), g(i, 3)]); K[i] = study(Rb); K[i] = tuple(K[i]) + (study(Rb, 10)[2],); ls.append((K[i][3] / K[i][3][0, 0])[[0, 0, 0, 1, 1, 2], [1, 2, 3, 0, 1, 0]].tolist()); ev.append((K[i][4] / K[i][4].mean()).tolist()); st.append([float((K[i][5] < f).double().mean()) for f in (.01, .03, .1, .3)])
    print('PART 1 bare papyrus: neighbours alike (0,1) (0,2) (0,3) (1,0) (1,1) (2,0):', np.round(np.mean(ls, 0), 3).tolist()); print('   layer directions, share of the noise, weakest to strongest:', np.round(np.median(ev, 0), 3).tolist()); print('   page directions under 1 / 3 / 10 / 30 % of the average noise:', np.round(np.mean(st, 0), 3).tolist(), f'{time.time()-T0:.0f} s', flush=True)
    one = torch.ones(1, dtype=D); names = ('a raw', 'b layers', 'c layers+grain', 'd other papyrus', 'e lag 10', 'f lag 10, soft')
    for q, i in enumerate(keep):
        oth = [k for k in keep if win[k] != win[i]]; j = oth[int(rng.integers(len(oth)))]; v = torch.from_numpy(np.nanmean(dif[segk != seg[i]], 0)).to(D); xs = [g(i, 0), g(i, 1)]; m, C, F, _, _, _, F10 = K[i]; mj, Cj, Fj = K[j][:3]; var = torch.eye(L, dtype=D); E = []
        for mu, c, f in ((m, var, None), (m, C, None), (m, C, F), (mj, Cj, Fj), (m, C, F10)): k = (v @ c @ v).sqrt(); E.append([z_of(x, None, v / k, mu, c, f) for x in xs])
        for s in (32, 16, 8):
            for y, x in pieces(sd[i], bad[i], s, rng): u = slice(y, y + s), slice(x, x + s); t = torch.from_numpy((sd[i] <= 0).astype(float)); soft = torch.from_numpy(gaussian_filter((sd[i] <= 0).astype(float), 2.))[u]; t = t[u]; gd = torch.from_numpy((~bad[i])[u].astype(float)); rows[s].append([q] + [strength(E[a][b], w_, y, x, s, F_, gd) for a, w_, F_ in ((0, t, None), (1, t, None), (2, t, F), (3, t, Fj), (4, t, F10), (4, soft, F10)) for b in (0, 1)])
    print(f'pieces read, {time.time()-T0:.0f} s', flush=True); out = {}
    for s in (32, 16, 8):
        R = np.array(rows[s]); pl = place[keep][R[:, 0].astype(int)]; sg = segk[R[:, 0].astype(int)]; cnt = {p: (pl == p).sum() for p in set(pl)}; w = np.array([1 / cnt[p] for p in pl]); A = lambda w: [auc(R[:, 1 + 2 * a], R[:, 2 + 2 * a], w) for a in range(6)]
        a0 = auc(R[:, 1], R[:, 2], w); print(f'size {s}: raw {a0:.3f}, {len(R)} pieces')
        if a0 >= .90 and s > 8: continue
        base = A(w); U = sorted(set(sg)); C4 = [(R[:, 1 + 2 * a][:, None] > R[:, 2 + 2 * a][None]).astype(np.float32) for a in range(6)]; B = []
        for _ in range(2000): c = dict(zip(*np.unique(rng.choice(U, len(U)), return_counts=True))); ww = (w * np.array([c.get(z, 0) for z in sg])).astype(np.float32); B.append([float(ww @ c4 @ ww / max(ww.sum() ** 2, 1e-9)) for c4 in C4])
        B = np.array(B); d = lambda a, b: (round(base[a] - base[b], 4), np.round(np.percentile(B[:, a] - B[:, b], [2.5, 97.5]), 4).tolist()); dp = [float((np.average(R[:, 1 + 2 * a], weights=w) - np.average(R[:, 2 + 2 * a], weights=w)) / np.sqrt(np.average((R[:, 2 + 2 * a] - np.average(R[:, 2 + 2 * a], weights=w)) ** 2, weights=w))) for a in range(6)]
        for a, n in enumerate(names): print(f'   {n:16s} beats bare papyrus {base[a]:.3f}   d-prime {dp[a]:.2f}   95 %', np.round(np.percentile(B[:, a], [2.5, 97.5]), 3).tolist())
        print('   studying bare papyrus (b-a):', *d(1, 0)); print('   cancelling the grain (c-b): ', *d(2, 1)); print('   own rather than other (c-d):', *d(2, 3)); break
    print(f'{time.time()-T0:.0f} s')
if __name__ == '__main__':
    if sys.argv[1] == 'test':          # made-up: strong grain, layers mixed, faint added ink: (b) must beat (a), (c) must beat (b), (d) must lose
        r = np.random.default_rng(1); n = 36; yy, xx = np.mgrid[:N, :N]; sd = np.stack([np.abs((xx - 64) * np.cos(t) + (yy - 64) * np.sin(t)) - 9 for t in r.uniform(0, 3.14, n)]).astype(np.float32); X = np.zeros((n, 4, L, N, N), np.float32); prof = np.exp(-.5 * ((np.arange(L) - 9) / 3) ** 2)
        for i in range(n): e = r.normal(size=(4, L, N, N + 8, N + 8)[:2] + (N + 8, N + 8)); e = sum(np.roll(e, (a, b), (2, 3)) * w for a, b, w in ((0, 0, 1), (0, 1, .6), (1, 0, .6), (1, 1, .4)))[..., 4:-4, 4:-4]; M = np.eye(L) + np.outer(p := r.normal(size=L), p) * .25; X[i] = np.einsum('ij,njyx->niyx', M, e); X[i, 0] += .16 * prof[:, None, None] * (sd[i] <= 0)
        w = np.array([f'P4_{i//3}_{i}' for i in range(n)]); main(X * 12 + 128, sd, np.zeros((n, N, N), bool), w, w)
    else: Z = np.load(f'{BIG}/FM_clearB.npz'); main(np.load(f'{BIG}/F_clearB.npy', mmap_mode='r'), Z['sd'], Z['bad'], Z['win'], Z['place'])

"""library2.py (lab scale128): the library reader's curve taken apart. library.py stopped growing the painted SCANS at 16x and the looks at 40; here every part grows, and each part also grows alone.
arms  all       scans (looks learned from 80 x dose scrolls, 6 looks more at each doubling) AND outlines (320 x dose) grow: full painted letters
      outlines  only outlines grow; ink's look stays as learned at 1x
      scans     only the scans and looks grow; the library stays at the 320 outlines of 1x
      win8/win12  pieces that recombine: the crop is read in overlapping windows of 8 or 12 px, each with its own library of cut pieces; the windows are averaged      mix = all + win8 averaged as log-odds
worlds  bars = two straight strokes, wall.py's own test crops (seed 5) | letters = made-up Greek stroke pieces (lab script0211, BANK_v1_30k, drawn from no real outline), 8 px averaged to 1; the test uses 40 handwriting pages the library never sees
Chosen on 60 training scrolls kept apart, per arm and dose: the grain strength (floor). Scans beyond 16x are read at the floor chosen at 16x. 95 %: scrolls redrawn 4 000 x, same crops in every arm.
"""
import sys, time, json, math; sys.path.insert(0, 'LABS/scale128/code'); import numpy as np, torch, wall; from toy import L, S; from grain2 import study
torch.set_num_threads(1); D = torch.float64; N = S * S; ONE = 320; FLOORS = (.01, .03, .1); BANK = 'LABS/script0211/out/BANK_v1_30k.npz'
def auc_rows(p, m):
    """score of each crop, ties count half; nan where a crop has under 9 ink or bare px (as toy.auc)"""
    up = p.argsort(stable=True, dim=1).argsort(1).double(); dn = N - 1 - (-p).argsort(stable=True, dim=1).argsort(1).double(); r = (up + dn) / 2; k = m.sum(1).double(); a = ((r * m).sum(1) / k.clamp(min=1) - (k - 1) / 2) / (N - k).clamp(min=1); a[(k <= 8) | (k >= N - 8)] = float('nan'); return a
class Bars:
    def __init__(s, seed): yy, xx = torch.meshgrid(torch.arange(S).float(), torch.arange(S).float(), indexing='ij'); s.x, s.y = xx.flatten() - 7.5, yy.flatten() - 7.5
    def draw(s, n, g, test=False): t = torch.rand(n, 2, 1, generator=g) * 3.1416; o = (torch.rand(n, 2, 1, generator=g) - .5) * 10; return ((s.x * t.cos() + s.y * t.sin() - o).abs().amin(1) < 1.6).float()
class Letters:
    def __init__(s, seed):
        z = np.load(BANK); page = z['meta'][:, 0]; b = z['M']; q = np.concatenate([np.unpackbits(b[i:i + 2000], axis=1).reshape(-1, 20, 8, 20, 8).mean((2, 4), dtype=np.float32) > .5 for i in range(0, len(b), 2000)]); u = np.unique(page); hold = np.random.default_rng(4711).choice(u, 40, replace=False); h = np.isin(page, hold); s.q = {True: torch.from_numpy(q[h]).float(), False: torch.from_numpy(q[~h]).float()}; s.info = dict(pages=len(u), test_pages=40, test_pieces=int(h.sum()), library_pieces=int((~h).sum())); s.perm = torch.randperm(len(s.q[False]), generator=torch.Generator().manual_seed(seed)); s.at = 0; s.buf = torch.zeros(0, N); s.g = torch.Generator().manual_seed(500 + seed)
    def draw(s, n, g, test=False):
        """a random 16 x 16 window of a piece's 20 x 20; windows with 9 to 247 ink px only. Library side: every piece once before any is used again"""
        Q = s.q[test]; buf = torch.zeros(0, N) if test else s.buf; r = torch.arange(S)
        while len(buf) < n:
            if test: i, h = torch.randint(0, len(Q), (600,), generator=g), g
            else: i, h = s.perm[torch.arange(s.at, s.at + 2000) % len(Q)], s.g; s.at += 2000
            a = torch.randint(0, 5, (len(i), 2), generator=h); w = Q[i[:, None, None], (a[:, :1] + r)[:, :, None], (a[:, 1:] + r)[:, None, :]].flatten(1); k = w.sum(1); buf = torch.cat([buf, w[(k > 8) & (k < N - 8)]])
        if not test: s.buf = buf[n:]
        return buf[:n]
def scrolls(G, n, g, src, fl, test=False, K=2):
    X, mb, f, A, u = wall.world(G, n, K, g, amp=0., raw=True); m = mb.view(G, n, N) if isinstance(src, Bars) and test else src.draw(G * n, g, test).view(G, n, N); X = X.view(G, n, L, N) + 1.1 * u[:, None, :, None] * m[:, :, None]
    if fl: Z = torch.einsum('gij,gnjp->gnip', A, torch.randn(G, n + K, L, N, generator=g)) * fl ** .5; X = X + Z[:, :n]; f = f + Z[:, n:].view_as(f)
    return X, m, f, A
def know(f, floor, idx=None): m, C, Sg = study(f, S, S, 3, True); Sg = Sg if idx is None else Sg[:, idx][:, :, idx]; t = Sg.diagonal(dim1=1, dim2=2).mean(1).view(-1, 1, 1); return m, C, Sg + floor * t * torch.eye(Sg.shape[1], dtype=D)
def stats(X, m, f, floors):
    mu, C, Sg = know(f, 0.); t = Sg.diagonal(dim1=1, dim2=2).mean(1).view(-1, 1, 1); I = torch.eye(N, dtype=D); o = {}
    for fl in floors: Pm = torch.cholesky_solve(m.transpose(1, 2).double(), torch.linalg.cholesky(Sg + fl * t * I)).float(); o[fl] = (torch.einsum('gij,gnjp,gpn->gi', C, X - mu[:, None], Pm), torch.einsum('gnp,gpn->g', m, Pm), C)
    return o
def looks(h, q, C, K, it=40):
    """EM: K looks (depth profile x strength); scroll g wears one of them"""
    g = torch.Generator().manual_seed(7); K = min(K, len(h)); v = torch.linalg.solve(C * q[:, None, None] + 5 * torch.eye(L), h[..., None])[..., 0]; V = v[torch.randperm(len(v), generator=g)[:K]].clone(); w = torch.full((K,), 1 / K)
    for _ in range(it): l = h @ V.T - .5 * torch.einsum('ki,gij,kj->gk', V, C, V) * q[:, None] + w.log(); r = torch.softmax(l, 1); w = (r.sum(0) + .1) / (len(h) + .1 * K); V = torch.linalg.solve(torch.einsum('gk,g,gij->kij', r, q, C) + 5 * torch.eye(L), (r.T @ h)[..., None])[..., 0]
    return V, w
def read(T, tasks, M):
    """tasks: name -> (floor, V, w, n) ; -> name -> ink chance (crops, N). One pass over the scrolls for each floor, all tasks share it"""
    X, m, f, A = T; G, n = X.shape[:2]; out = {k: torch.zeros(G * n, N) for k in tasks}
    for fl in sorted({t[0] for t in tasks.values()}):
        mine = {k: t for k, t in tasks.items() if t[0] == fl}; top = max(t[3] for t in mine.values()); B = M[:top]; mu, C, Sg = know(f, fl)
        for g in range(G):
            P = torch.cholesky_inverse(torch.linalg.cholesky(Sg[g])).float(); MP = B @ P; q = (MP * B).sum(1); Y = torch.einsum('ij,njp->nip', C[g], X[g] - mu[g]) @ MP.T
            for k, (_, V, w, c) in mine.items():
                e = -.5 * torch.einsum('ki,ij,kj->k', V, C[g], V)[:, None] * q[:c] + w.log()[:, None]
                for i in range(n): out[k][g * n + i] = torch.softmax(torch.logsumexp(V @ Y[i][:, :c] + e, 0), 0) @ B[:c]
    return out
def windows(T, tasks, M, s, st=4, cap=24000):
    """the same reading in overlapping s x s windows; each window is judged on its own px with the pieces cut from all windows of the library's outlines (equal cuts are kept once, with their count)"""
    X, m, f, A = T; G, n = X.shape[:2]; r = torch.arange(S * S).view(S, S); W = [r[a:a + s, b:b + s].flatten() for a in range(0, S - s + 1, st) for b in range(0, S - s + 1, st)]; out = {}; bit = 2. ** torch.arange(s * s % 53 if s * s < 53 else 52, dtype=D)
    for k, (fl, V, w, c) in tasks.items():
        cut = torch.cat([M[:c][:, i] for i in W]); u, cnt = torch.unique(cut, dim=0, return_counts=True)
        if len(u) > cap: o = cnt.argsort(descending=True, stable=True)[:cap]; u, cnt = u[o], cnt[o]
        lp = (cnt / cnt.sum()).log(); mu, C, Sg = know(f, fl, W[0]); p = torch.zeros(G * n, N); hit = torch.zeros(N)
        for i in W: hit[i] += 1
        for g in range(G):
            P = torch.cholesky_inverse(torch.linalg.cholesky(Sg[g])).float(); MP = u @ P; e = -.5 * torch.einsum('ki,ij,kj->k', V, C[g], V)[:, None] * (MP * u).sum(1) + w.log()[:, None] + lp; Z = torch.einsum('ij,njp->nip', C[g], X[g] - mu[g])
            for i in W: Y = Z[:, :, i] @ MP.T; p[g * n:g * n + n, i] += torch.stack([torch.softmax(torch.logsumexp(V @ Y[j] + e, 0), 0) @ u for j in range(n)])
        out[k] = p / hit
    return out
lo = lambda p: (p.clamp(1e-4, 1 - 1e-4) / (1 - p.clamp(1e-4, 1 - 1e-4))).log()
def main(world, seed, mx, fl, fn, wins=(8,)):
    t0 = time.time(); src = (Bars if world == 'bars' else Letters)(seed); g = torch.Generator().manual_seed(1000 + seed); dose = [2 ** i for i in range(9) if 2 ** i <= mx]; T = scrolls(150, 2, torch.Generator().manual_seed(5), src, fl, test=True); Tv = scrolls(60, 2, torch.Generator().manual_seed(77 + seed), src, fl); say = lambda **k: print(json.dumps(dict(world=world, seed=seed, noise=fl, **k)), flush=True)
    if world == 'letters': say(**src.info)
    ms, st = [], {f: [[], [], []] for f in FLOORS}; done = 0; R = {}; base = None; pick = {}
    for i, d in enumerate(dose):
        fs = FLOORS if d <= 16 else (pick[('all', 16)],)
        while done < 80 * d: G = min(160, 80 * d - done); X, m, f, _ = scrolls(G, 4, g, src, fl); ms.append(m.reshape(-1, N)); done += G; [[a.append(b) for a, b in zip(st[k], v)] for k, v in stats(X, m, f, fs).items()]
        M = torch.cat(ms); Vs = {k: looks(*[torch.cat(a) for a in st[k]], 6 + 6 * i) for k in fs}; base = base or Vs; tasks = {}
        for arm, look, n in (('all', Vs, ONE * d), ('outlines', base, ONE * d), ('scans', Vs, ONE)): v = read(Tv, {k: (k, *look[k], min(n, 2560)) for k in (fs if arm != 'outlines' else FLOORS) if k in look}, M); sc = {k: float(auc_rows(p, Tv[1].view(-1, N)).nanmean()) for k, p in v.items()}; k = max(sc, key=sc.get); pick[(arm, d)] = k; tasks[arm] = (k, *look[k], n)
        p = read(T, tasks if d > 1 else {'all': tasks['all']}, M); y = T[1].view(-1, N)
        if d == 1: p['outlines'] = p['scans'] = p['all']
        for s in wins if d <= 32 else (): p[f'win{s}'] = windows(T, {'w': tasks['all']}, M, s)['w']; p[f'mix{s}'] = torch.sigmoid((lo(p['all']) + lo(p[f'win{s}'])) / 2)
        for a, q in p.items(): R[(a, d)] = auc_rows(q, y).numpy()
        near = torch.cat([((y[j:j + 50] @ M.T) / (y[j:j + 50].sum(1)[:, None] + M.sum(1) - y[j:j + 50] @ M.T)).amax(1) for j in range(0, len(y), 50)]); say(dose=d, **{a: round(float(np.nanmean(R[(a, d)])), 4) for a in p}, floor=pick[('all', d)], looks=len(Vs[fs[0]][0]), closest_outline_overlap=round(float(near.mean()), 3), sec=round(time.time() - t0))
    np.savez(fn, **{f'{a}|{d}': v for (a, d), v in R.items()}); r = np.random.default_rng(0); idx = r.integers(0, 150, (4000, 150))
    def ci(a, b): x = (R[a] - R[b]).reshape(150, 2); num, den = np.nansum(x, 1), (~np.isnan(x)).sum(1); z = num[idx].sum(1) / den[idx].sum(1); return [round(float(num.sum() / den.sum()), 4)] + np.round(np.percentile(z, [2.5, 97.5]), 4).tolist()
    say(steps_all={f'{a}->{b}x': ci(('all', b), ('all', a)) for a, b in zip(dose, dose[1:])}); say(first_to_last={a: ci((a, dose[-1]), (a, 1)) for a in ('all', 'outlines', 'scans')}); say(all_minus_outlines=ci(('all', dose[-1]), ('outlines', dose[-1])), sec=round(time.time() - t0))
    if wins: d = min(32, mx); say(**{f'{a}_minus_all_{d}x': ci((a, d), ('all', d)) for s in wins for a in (f'win{s}', f'mix{s}')}); say(**{f'{a}_minus_all_1x': ci((a, 1), ('all', 1)) for s in wins for a in (f'win{s}', f'mix{s}')})
if __name__ == '__main__': main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), sys.argv[5])

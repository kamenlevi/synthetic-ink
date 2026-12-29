"""lab learned4 trial.py: how many letters does a painter need before it learns ink and not the letters by heart? No reader, one core. FILED BEFORE ITS FIRST NUMBER (22 Dec 2026).
A small version of L4 (same loss, same region rule, 17 layers at once, widths 16/24/32, windows of 48 px round a stroke px) learns from N letters; then, on letters at places it never saw and on its own teaching letters, the same noise is taken off once with the switch on ink and once on bare.
  main number   gain = loss(switch bare) - loss(switch ink) on REAL letters, in % of the loss, mean of 5 noise levels; NEW = places never seen, OWN = teaching letters. Learned by heart = OWN - NEW
  second        the same on bare spots with the switches turned round
Control: arm 'mixed' has the switch dealt out at random (half the bare spots called ink): gain on NEW must hold 0.
"""
import sys, os, time, resource; av = sys.argv[1:]; sys.argv = ['x']; H = 'LABS/'; sys.path[:0] = [f'{H}/learned4/code', f'{H}/match/code']
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ[v] = '1'
import gen4b as G, numpy as np, torch; torch.set_num_threads(1); c, W, Q = G.c, (16, 24, 32), 48; LEV = (4., 2., .5, -1., -3.); T9 = 'DISK/LAB_LEARNED4'
def p4():
    X, M = np.load(f'{T9}/P4.npy', mmap_mode='r'), np.load(f'{T9}/P4_meta.npz'); I = np.flatnonzero(~M['test']); u = np.random.default_rng(972203).permutation(np.unique(M['place'][I])); te = set(u[:len(u) // 3]); return [(X[i], M_['sd'][i], str(M['place'][i]), M['place'][i] in te) for M_ in ({'sd': M['sd']},) for i in I]          # side B's half 0, kept for the reader look, takes no part
def store():
    from base import Side; S = [Side(q) for q in 'AB']; n = sum(s.n for s in S); X = np.lib.format.open_memmap(f'{T9}/P4.npy', 'w+', np.uint8, (n, 3, 17, 96, 96)); k = 0; sd, pl, te = [], [], []
    for q, s in zip('AB', S):
        A = np.load(s.fn, mmap_mode='r')
        for i in range(s.n): X[k] = A[i][[0, 2, 3]][:, :, c, c]; k += 1; sd.append(s.sd[i][c, c]); pl.append(q + str(s.place[i])); te.append(q == 'B' and bool(s.fit[i]))
    X.flush(); np.savez(f'{T9}/P4_meta.npz', sd=np.array(sd, np.float32), place=np.array(pl), test=np.array(te)); print(n, 'letters stored,', sum(te), 'kept for the test')
def s139():
    d = f'{H}/ink139/big'; M = np.load(f'{d}/META.npz'); L, B = np.load(f'{d}/X_MOVED.npy', mmap_mode='r'), np.load(f'{d}/X_bare.npy', mmap_mode='r'); pl = M['place'].astype(str); sd = M['sd']; u = np.random.default_rng(972200).permutation(np.unique(pl)); te = set(u[:len(u) // 3]); return [(np.concatenate([L[i][None], B[i][1:3]])[:, :, c, c], sd[i][c, c], pl[i], pl[i] in te) for i in range(len(pl))]
def main(name, N, seed, steps, *o):
    t0 = time.time(); N, seed, steps = int(N), int(seed), int(steps); mixed = 'mixed' in o; D = (p4 if name == 'P4' else s139)(); te = [d for d in D if d[3]]; tr = [d for d in D if not d[3]]; g = np.random.default_rng([972201, seed]); u = g.permutation(sorted({d[2] for d in tr})); tr = [d for p in u for d in tr if d[2] == p][:N] if N else tr; assert not {d[2] for d in tr} & {d[2] for d in te}
    MU, SD = (G.MU, G.SD) if name == 'P4' else (lambda z: (float(z.mean()), float(z.std())))(np.stack([d[0][1:] for d in tr]).astype(np.float32)); pts = [np.argwhere(d[1] <= 0) for d in tr]
    def win(d, a, p): y, x = (int(np.clip(v - Q // 2, 0, 96 - Q)) for v in p); return (d[0][a][:, y:y + Q, x:x + Q].astype(np.float32) - MU) / SD, d[1][y:y + Q, x:x + Q].astype(np.float32)
    DV = G.DEV; T = lambda v: torch.from_numpy(np.ascontiguousarray(np.stack(v))).float().to(DV); torch.manual_seed(seed); M = G.Net(w=W).to(DV); f = o[o.index('from') + 1] if 'from' in o else None; f and M.load_state_dict(torch.load(f, map_location='cpu')); lr = 1e-3 if f else 2e-3; opt = torch.optim.AdamW(M.parameters(), lr=lr, weight_decay=.01); sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=.1); E = [v.detach().clone() for v in M.state_dict().values()]
    out = f"{H}/learned4/big/TR_{name}_{N}_{seed}_{steps}{'_mixed' if mixed else ''}{'_ft' if f else ''}"; have = os.path.exists(out + '.pt')
    for t in range(0 if have else steps):
        X, S, I = [], [], []
        for k in range(16):
            j = int(g.integers(len(tr))); a = 0 if k % 2 else int(g.integers(1, 3)); x, s = win(tr[j], a, pts[j][g.integers(len(pts[j]))]); fl = g.random(2) < .5; x, s = (x[..., ::-1], s[..., ::-1]) if fl[0] else (x, s); x, s = (x[:, ::-1], s[::-1]) if fl[1] else (x, s); X.append(x); S.append(s); I.append(float(g.random() < .5) if mixed else float(a == 0))
        R, K = G.region(np.stack(S)); l = G.loss(M, T(X), T(R), T(K), torch.tensor(I, device=DV), None).mean(); opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(M.parameters(), 1.); opt.step(); sch.step(); d = min(.995, (1 + t) / (10 + t)); torch._foreach_mul_(E, d); torch._foreach_add_(E, list(M.state_dict().values()), alpha=1 - d)
    M.load_state_dict(torch.load(out + '.pt', map_location=DV) if have else dict(zip(M.state_dict(), E))); M.eval(); have or torch.save({k: v.cpu() for k, v in M.state_dict().items()}, out + '.pt'); M.cpu(); t1 = time.time() - t0; print(f'   {steps} steps, {t1:.0f} s, {time.process_time():.0f} s of processor', flush=True)
    if 'fit' in o: return
    @torch.no_grad()
    def look(P, n):
        """-> gain in % for each letter: real letters, bare spots; places"""
        r = np.random.default_rng(972202); J = r.permutation(len(P))[:n]; o = []
        for k in range(0, len(J), 8):          # 8 letters x (letter, bare spot) at a time; both switches see the same noise
            z = []
            for j in J[k:k + 8]: q = np.argwhere(P[j][1] <= 0); p = q[r.integers(len(q))]; z += [win(P[j], a, p) for a in (0, 1)]
            x = T([v[0] for v in z]); R, K = (torch.from_numpy(v) for v in G.region(np.stack([v[1] for v in z]))); m = len(z); L = np.zeros((m, 2))
            for i, lev in enumerate(LEV):
                e = torch.randn((m // 2, 1) + x.shape[1:], generator=torch.Generator().manual_seed(int(J[k]) * 10 + i)).expand(-1, 2, -1, -1, -1).reshape(x.shape); lam = torch.full((m,), lev); a, s = (v[:, None, None, None] for v in G.al(lam)); xt = torch.where(R[:, None] > 0, a * x + s * e, x); v = a * e - s * x
                for w in (0, 1): L[:, w] += ((((M(xt, R, K, torch.full((m,), float(w)), lam) - v) ** 2) * K[:, None]).sum((1, 2, 3)) / K[:, None].sum((1, 2, 3)) / 17).numpy()
            for h in range(0, m, 2): o.append(((L[h, 0] - L[h, 1]) / L[h, 0] * 100, (L[h + 1, 1] - L[h + 1, 0]) / L[h + 1, 1] * 100))
        return np.array(o), np.array([P[j][2] for j in J])
    def ci(v, pl): u, i = np.unique(pl, return_inverse=True); g = np.random.default_rng(1); I = [np.flatnonzero(i == k) for k in range(len(u))]; b = [v[np.concatenate([I[k] for k in g.integers(0, len(u), len(u))])].mean() for _ in range(1000)]; return '%+.2f [%+.2f, %+.2f]' % (v.mean(), *np.quantile(b, (.025, .975)))
    new, own = look(te, 160), look(tr, 160); np.savez(out + '.npz', new=new[0], np_=new[1], own=own[0], op=own[1])
    print(f"{name} N {len(tr)} letters {len({d[2] for d in tr})} places{' MIXED' if mixed else ''}{' after P4' if f else ''} | gain of the ink switch, % of the loss: letters NEW {ci(new[0][:, 0], new[1])} OWN {ci(own[0][:, 0], own[1])} | bare spots NEW {ci(new[0][:, 1], new[1])} OWN {ci(own[0][:, 1], own[1])} | {t1:.0f} + {time.time() - t0 - t1:.0f} s, {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9:.2f} GB", flush=True)
RUNS = [('P4', 0, 0, 2500), ('S139', 0, 0, 2500), ('S139', 0, 1, 1200, 'from', 'P4_0_0_2500'), ('P4', 120, 0, 2500), ('S139', 0, 0, 2500, 'mixed'), ('P4', 60, 0, 2500), ('P4', 240, 0, 2500), ('P4', 0, 0, 2500, 'mixed'), ('S139', 0, 1, 2500)]          # order changed 22 Dec 07:45, before any number: the deciding ones first, the turn may be too short for all nine
def card(minutes=7.):
    """on the card: the trainings only, one after the other, no new one after 'minutes' minus the longest so far; the looks follow on the processor"""
    t0 = time.time(); L = 0.
    for q in RUNS:
        if time.time() - t0 + L > 60 * float(minutes): print('stopped before', q); break
        a = time.time(); print(q, flush=True); main(*(f'{H}/learned4/big/TR_{v}.pt' if v == 'P4_0_0_2500' else v for v in q), 'fit'); L = max(L, time.time() - a)
if __name__ == '__main__': card(*av[1:]) if av[0] == 'card' else main(*(f'{H}/learned4/big/TR_{v}.pt' if v == 'P4_0_0_2500' else v for v in RUNS[int(av[1])])) if av[0] == 'look' else store() if av[0] == 'store' else main(*av)

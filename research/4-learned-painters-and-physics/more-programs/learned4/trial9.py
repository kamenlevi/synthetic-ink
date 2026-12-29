"""lab learned4 trial9.py: what makes a painter use its ink switch? FILED BEFORE ITS FIRST NUMBER (22 Dec 2026, 08:1x). Eight tiny painters trained at once (stack of trial8.py, passed), same teaching letters and test places as trial.py. Arms: map = the outline's map carries the switch's sign (+1 ink, -1 bare); lin = the painter starts from the exactly solved linear painter (lin.py) and learns only what it misses.
MAIN NUMBER, paired on the same letters and the same noise at places never seen: gain of the ink switch (% of the loss, mean of letters and bare spots) of the trained painter MINUS the linear painter's alone. HOW TO READ IT: 'map' and 'lin' go into the big painter if P4 lin+map gains more than P4 plain with the interval above 0; the network LEARNS SOMETHING BEYOND the linear tables only if the difference to linear alone lies above 0 (interval); 0139's letters can teach a painter only if S139 lin+map's own gain on new places lies above 0, and network learning from them only if its difference does. Learned by heart = the same difference on teaching letters, far above the one on new places. Control: labels dealt at random, tables too, gain must hold 0.
"""
import sys, os, time, glob; AV = sys.argv[1:]; sys.argv = ['x']; L4 = 'LABS/learned4'; sys.path[:0] = [f'{L4}/code', 'LABS/match/code']
import trial8 as E8, trial as TR, lin as LI, gen4b as G, numpy as np, torch; from trial8 import One, Stack, Q, W; LEV = TR.LEV; NB = 2
#        letters, number, start, labels, map, lin
ARMS = [('P4', 0, 0, '', 0, 0), ('P4', 0, 0, '', 1, 0), ('P4', 0, 0, '', 0, 1), ('P4', 0, 0, '', 1, 1), ('P4', 120, 0, '', 1, 1), ('P4', 60, 0, '', 1, 1), ('P4', 240, 0, '', 1, 1), ('P4', 0, 0, 'mixed', 1, 1)]
LATER = [('S139', 0, 0, '', 1, 1), ('S139', 0, 0, '', 1, 0)]          # taken out 22 Dec 08:05, before any number: the checker wants the 0139 window list first
nm = lambda a: f"{a[0]}_{a[1]}_{a[2]}{'_mixed' if a[3] else ''}{'_map' if a[4] else ''}{'_lin' if a[5] else ''}"
class Arm(One):
    def __init__(s, a):
        super().__init__(*a[:4]); s.a = a; f = f'{L4}/big/T9_tab_{a[0]}_{a[1]}{a[3]}.pt'; s.te = [d for d in One.D[a[0]] if d[3]]; s.g = np.random.default_rng([972209, a[2]])
        if a[5] and not os.path.exists(f):
            r = np.random.default_rng(972210); u = lambda d, k: ((np.asarray(d[0][k], np.float32) - s.MU) / s.SD, d[1]); I, N = [], []
            for i, d in enumerate(s.tr): p = [u(d, 0), u(d, 1 + i % 2)]; q = a[3] and r.random() < .5; I.append(p[1 if q else 0]); N.append(p[0 if q else 1])
            torch.save(LI.tables(I, N, NB, 4), f)
        s.T = torch.load(f) if a[5] else dict(W=torch.zeros(2, 29, 17, 17, 2 * NB + 1, 2 * NB + 1), b=torch.zeros(2, 29, 17))
class Stack9(Stack):
    def __init__(s, arms, nets, dev, steps, lr): super().__init__(nets, dev, steps, lr); s.T = {k: torch.stack([a.T[k] for a in arms]).to(dev) for k in ('W', 'b')}; s.m, s.l = (torch.tensor([float(a.a[k]) for a in arms], device=dev) for k in (4, 5))
    def losses(s, x0, R, K, ink, lam, e):
        m, n = x0.shape[:2]; a, q = (v[:, :, None, None, None] for v in G.al(lam)); xt = a * x0 + q * e; v = a * e - q * x0; w = R[:, :, None]; mm, ll = s.m[:, None, None, None], s.l[:, None, None, None, None]
        with torch.no_grad(): T = {k: t.repeat_interleave(n, 0) for k, t in s.T.items()}; h = LI.v(T, xt.flatten(0, 1), K.flatten(0, 1), ink.flatten(), lam.flatten()).view(x0.shape) * ll
        p = h + s.f(s.P, torch.where(w > 0, xt, x0), R, K * (1 - mm + mm * (2 * ink[:, :, None, None] - 1)), ink, lam); return ((((p - v) ** 2) * w).sum((2, 3, 4)) / w.sum((2, 3, 4)) / 17).mean(1)
def out(M, a, T, xt, xin, R, K, ink, lam):
    """one trained painter's answer for a batch; M None = its linear tables alone"""
    h = LI.v(T, xt, K, ink, lam) if a[5] else 0.; return h if M is None else h + M(xin, R, K * (2 * ink[:, None, None] - 1) if a[4] else K, ink, lam)
def card(minutes):
    t0 = time.time(); A = [Arm(a) for a in ARMS]; print(f'tables and letters {time.time() - t0:.0f} s', flush=True); dev = G.DEV; f = lambda S: S.losses(*E8.feed(A, dev), *E8.draw(len(A), dev)); S = Stack9(A, E8.fresh([type('o', (), dict(id=a[:4])) for a in ARMS]), dev, 100, 2e-3)
    for t in range(40):
        if t == 10: float(l.sum().detach()); b = time.time()
        l = f(S); S.step(l)
    float(l.sum().detach()); v = (time.time() - b) / 30; steps = min(2500, int((float(minutes) * 60 - (time.time() - t0) - 15) / v / 1.08) // 100 * 100); print(f'{len(A)} painters at once, {v:.3f} s a step -> {steps} steps for all', flush=True)
    if steps < 600: sys.exit(5)
    torch.manual_seed(972211); S = Stack9(A, E8.fresh([type('o', (), dict(id=a[:4])) for a in ARMS]), dev, steps, 2e-3); H = []
    for t in range(steps):
        l = f(S); S.step(l); H.append(l.detach())
        if (t + 1) % (steps // 5) == 0: print(f'   step {t + 1}:', ' '.join(f'{x:.4f}' for x in torch.stack(H[-(steps // 5):]).mean(0).tolist()), f'| {time.time() - t0:.0f} s', flush=True)
    for i, a in enumerate(ARMS): torch.save(dict(M=S.state(i), steps=steps), f'{L4}/big/T9_{nm(a)}.pt')
    print('kept', len(ARMS), 'painters', flush=True)
@torch.no_grad()
def look(k, n=160):
    t0 = time.time(); a = ARMS[int(k)]; A = Arm(a); M = G.Net(w=W); z = torch.load(f'{L4}/big/T9_{nm(a)}.pt'); M.load_state_dict(z['M']); M.eval(); ref = a[:5] + (1,); T = Arm(ref).T; res = []
    for tag, P in (('NEW', A.te), ('OWN', A.tr)):
        r = np.random.default_rng(972202); J = r.permutation(len(P))[:n]; L = np.zeros((len(J), 2, 2, 2)); pl = np.array([P[j][2] for j in J])          # letter, spot, painter / linear alone, switch
        for b in range(0, len(J), 8):
            X, S = [], []
            for j in J[b:b + 8]: d = P[j]; q = np.argwhere(d[1] <= 0); y, x = (int(np.clip(v - Q // 2, 0, 96 - Q)) for v in q[r.integers(len(q))]); X += [(np.asarray(d[0][s][:, y:y + Q, x:x + Q], np.float32) - A.MU) / A.SD for s in (0, 1)]; S += [d[1][y:y + Q, x:x + Q]] * 2
            x = torch.from_numpy(np.stack(X)); R, K = (torch.from_numpy(v) for v in G.region(np.stack(S))); m = len(x)
            for i, lev in enumerate(LEV):
                e = torch.randn((m // 2, 1) + x.shape[1:], generator=torch.Generator().manual_seed(int(J[b]) * 10 + i)).expand(-1, 2, -1, -1, -1).reshape(x.shape); lam = torch.full((m,), lev); al, s = (v[:, None, None, None] for v in G.al(lam)); xt = al * x + s * e; xin = torch.where(R[:, None] > 0, xt, x); v = al * e - s * x
                for w in (0, 1):
                    ink = torch.full((m,), float(w))
                    for c, p in enumerate((out(M, a, T, xt, xin, R, K, ink, lam), out(None, ref, T, xt, xin, R, K, ink, lam))): L[b:b + m // 2, :, c, w] += ((((p - v) ** 2) * K[:, None]).sum((1, 2, 3)) / K.sum((1, 2)) / 17 / len(LEV)).numpy().reshape(-1, 2)
        gi, gb = (L[:, 0, :, 0] - L[:, 0, :, 1]) / L[:, 0, :, 0].mean(0) * 100, (L[:, 1, :, 1] - L[:, 1, :, 0]) / L[:, 1, :, 1].mean(0) * 100; both = (gi + gb) / 2; hit = (gi + gb > 0).astype(float); u = np.unique(pl); I = [np.flatnonzero(pl == p) for p in u]; g = np.random.default_rng(1); D = [np.concatenate([I[h] for h in g.integers(0, len(u), len(u))]) for _ in range(1000)]; ci = lambda v, f='%+.2f': f'{f} [{f}, {f}]' % (v.mean(), *np.quantile([v[d].mean() for d in D], (.025, .975))); best = L[:, 0, :, 1].mean(0) + L[:, 1, :, 0].mean(0); res.append(L)
        print(f"{nm(a)} | {len(A.tr)} letters | {tag}: gain {ci(both[:, 0])} (letters {gi[:, 0].mean():+.2f}, bare {gb[:, 0].mean():+.2f}), linear alone {ci(both[:, 1])}, trained minus linear {ci(both[:, 0] - both[:, 1])} | pairs right {ci(hit[:, 0], '%.3f')}, linear {ci(hit[:, 1], '%.3f')} | loss with the right switch {best[0] / 2:.4f}, linear {best[1] / 2:.4f} | {z['steps']} steps, {time.time() - t0:.0f} s", flush=True)
    np.savez(f'{L4}/out/T9_{nm(a)}.npz', new=res[0], own=res[1])
def test():
    A = [Arm(ARMS[k]) for k in (4, 5)]; N = [G.Net(w=W) for _ in A]; [torch.nn.init.normal_(n.o[-1].weight, 0, .01) for n in N]; S = Stack9(A, N, 'cpu', 50, 2e-3); torch.manual_seed(5); X, R, K, ink = E8.feed(A, 'cpu'); lam, e = E8.draw(2, 'cpu'); l = S.losses(X, R, K, ink, lam, e); w = 0.
    for i, a in enumerate(A): al, q = (v[:, None, None, None] for v in G.al(lam[i])); xt = al * X[i] + q * e[i]; r = R[i][:, None]; p = out(N[i], a.a, a.T, xt, torch.where(r > 0, xt, X[i]), R[i], K[i], ink[i], lam[i]); w = max(w, abs(float(l[i]) - float(((((p - (al * e[i] - q * X[i])) ** 2) * r).sum((1, 2, 3)) / r.sum((1, 2, 3)) / 17).mean())))
    print('PASS' if w < 1e-4 else 'FAIL', f'training and look use the same painter: loss differs by {w:.1e} (losses {[round(float(v), 3) for v in l]})')
    with torch.no_grad(): S0 = Stack9(A, E8.fresh([type('o', (), dict(id=a.a[:4])) for a in A]), 'cpu', 50, 2e-3); s2 = Stack9([Arm(ARMS[1])] * 2, E8.fresh([type('o', (), dict(id=a.a[:4])) for a in A]), 'cpu', 50, 2e-3); q0, q1 = S0.losses(X, R, K, ink, lam, e).mean(), s2.losses(X, R, K, ink, lam, e).mean()
    print('PASS' if q0 < .75 * q1 else 'FAIL', f'an untrained painter with the linear start is far ahead of one without: loss {float(q0):.3f} against {float(q1):.3f}')
if __name__ == '__main__': dict(test=test, card=lambda: card(AV[1]), look=lambda: look(AV[1]))[AV[0]]()

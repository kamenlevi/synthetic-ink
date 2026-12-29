"""lab learned4 ceiling.py: how much CAN the ink switch gain? The same question and the same unit as trial.py (loss with the wrong switch minus loss with the right one, % of the loss, mean of five noise levels), for the best LINEAR painter, which has a closed solution: every px's 17 layers are guessed from the 5 x 5 px round it in all layers. Ink and bare each get their own; the noise is averaged out exactly, nothing is drawn. No reader, no training by steps. If the linear painter gains clearly on NEW places and the network gains 0, the network's training is at fault and not the letters.
"""
import sys, os, time; AV = sys.argv[1:]; sys.argv = ['x']; L4 = 'LABS/learned4'; sys.path[:0] = [f'{L4}/code', 'LABS/match/code']
import trial as TR, gen4b as G, numpy as np, torch; LEV = TR.LEV; RHO = (0., .5); B = int(os.environ.get('NB', 2)); THIN = int(os.environ.get('THIN', 1)); O = [(y, x) for y in range(-B, B + 1) for x in range(-B, B + 1)]; mid = O.index((0, 0)); P = 17 * len(O); C0 = np.arange(mid * 17, mid * 17 + 17)
def px(d, a, MU, SD):
    k = np.argwhere(d[1][2:-2, 2:-2] <= 0)[::THIN] + 2; x = (np.asarray(d[0][a], np.float32) - MU) / SD; return np.concatenate([x[:, k[:, 0] + y, k[:, 1] + z].T for y, z in O], 1)
def solve(M, C, lev):
    """best guess of x0 (middle px) from a x + s e: weights W (P, 17) and constant b"""
    a, s = (float(v) for v in G.al(torch.tensor(lev))); K = a * a * C + s * s * np.eye(P); W = np.linalg.solve(K, a * C[:, C0]); return W, M[C0] - a * M @ W, a, s
def main(name, *N):
    t0 = time.time(); D = (TR.p4 if name == 'P4' else TR.s139)(); te, al_ = [d for d in D if d[3]], [d for d in D if not d[3]]; MU, SD = (G.MU, G.SD) if name == 'P4' else (lambda z: (float(z.mean()), float(z.std())))(np.stack([d[0][1:] for d in al_]).astype(np.float32)); r = np.random.default_rng(972208); te = [te[i] for i in r.permutation(len(te))[:160]]
    for n, mix in [(int(v), False) for v in N] + [(int(N[-1]), True)]:
        g = np.random.default_rng([972201, 0]); u = g.permutation(sorted({d[2] for d in al_})); tr = [d for p in u for d in al_ if d[2] == p]; tr = tr[:n] if n else tr; S = [np.zeros((P + 1, P + 1)), np.zeros((P + 1, P + 1))]
        for i, d in enumerate(tr):
            for a in (0, 1 + i % 2): x = px(d, a, MU, SD); x = np.c_[x, np.ones(len(x), np.float32)]; w = int(a == 0) if not mix else int(r.random() < .5); S[w] += x.T @ x / len(x)
        S = [v / v[-1, -1] for v in S]; Po = (S[0] + S[1]) / 2; T = {}
        for rho in RHO:
            for w in (0, 1): q = (1 - rho) * S[w] + rho * Po; M = q[-1, :-1]; C = q[:-1, :-1] - np.outer(M, M); T[rho, w] = [solve(M, C, l) for l in LEV]
        def gain(Z):
            o = np.zeros((len(Z), 2, len(RHO), len(LEV), 2))
            for i, d in enumerate(Z):
                for a in (0, 1):
                    x = px(d, a, MU, SD); y = x[:, C0]
                    for j, rho in enumerate(RHO):
                        for w in (0, 1):
                            for l, (W, b, al, s) in enumerate(T[rho, w]): o[i, a, j, l, w] = (((y - al * (x @ W.astype(np.float32)) - b) ** 2).mean() + s * s * (W ** 2).sum() / 17) / s ** 2
            return o
        tag = f"{name} {len(tr)} letters {len({d[2] for d in tr})} places{' LABELS AT RANDOM' if mix else ''}"
        for nm, Z in (('NEW', te), ('OWN', [tr[i] for i in r.permutation(len(tr))[:80]])):
            o = gain(Z); pl = np.array([d[2] for d in Z]); m = o.mean(3); gi = (m[:, 0, :, 0] - m[:, 0, :, 1]) / m[:, 0, :, 0] * 100; gb = (m[:, 1, :, 1] - m[:, 1, :, 0]) / m[:, 1, :, 1] * 100; both = (gi + gb) / 2; hit = ((o[:, 0, :, :, 0] - o[:, 0, :, :, 1]).sum(2) > (o[:, 1, :, :, 0] - o[:, 1, :, :, 1]).sum(2)).mean(0); uq = np.unique(pl); I = [np.flatnonzero(pl == p) for p in uq]; bt = np.array([both[np.concatenate([I[k] for k in r.integers(0, len(uq), len(uq))])].mean(0) for _ in range(500)]); lo, hi = np.quantile(bt, (.025, .975), axis=0); lv = o[:, 0, 1, :, 0].mean(0) - o[:, 0, 1, :, 1].mean(0); print(f'{tag} | {nm}: ' + '; '.join(f'rho {q}: ink {a:+.2f} bare {b:+.2f} both {c_:+.2f} [{x:+.2f}, {y:+.2f}]' for q, a, b, c_, x, y in zip(RHO, gi.mean(0), gb.mean(0), both.mean(0), lo, hi)) + f' % | pairs right {hit.round(3).tolist()} | loss {m[:, 0, 1, 1].mean():.3f}, ink gain by noise level {dict(zip(LEV, (lv / o[:, 0, 1, :, 0].mean(0) * 100).round(2).tolist()))} | {time.time() - t0:.0f} s', flush=True)
main(*AV)

"""
Printed beside, report-only, from the generator's own training letters: what the old rule gave, what it gives on bare against bare, and a cross-checked estimate (weak: its test finds .05 of a planted .15).
excess(places) = mean Cov(letter - bare site) - mean Cov(bare site after shift and gains - other bare site): pairs inside one window, so window brightness cancels. Directions come from one random half of the places, their size from the other half, both ways;
a direction is kept only if its size on the other half is above one standard error (200 redraws of places). Also prints what the old rule gives when there is NO excess (bare 2 in place of the letter)."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from train import *
def cov(a, w): m = (a * w[:, None]).sum(0) / w.sum(); return ((a - m) * w[:, None]).T @ (a - m) / w.sum()
def exc(E, w): l, b1, b2, t1, t2 = E; return .5 * (cov(l - b1, w) + cov(l - b2, w)) - .5 * (cov(t1 - b2, w) + cov(t2 - b1, w))
def checked(E, pl, g, top=3):
    u, ix = np.unique(pl, return_inverse=True); half = np.zeros(len(u), bool); half[g.permutation(len(u))[:len(u) // 2]] = True; D = np.zeros((17, 17)); kept = []
    for a in (True, False):
        va, wa = np.linalg.eigh(exc(E, (half[ix] == a).astype(float))); o = np.flatnonzero(half != a)
        for v in wa.T[::-1][:top]:
            q = v @ exc(E, (half[ix] != a).astype(float)) @ v; b = [v @ exc(E, np.bincount(g.choice(o, len(o)), minlength=len(u))[ix].astype(float)) @ v for _ in range(200)]; se = np.std(b)
            if q > se: D += .5 * q * np.outer(v, v); kept.append((round(float(q ** .5), 3), round(float(se / 2 / q ** .5), 3)))
    w, V = np.linalg.eigh(D); return V * np.sqrt(np.clip(w, 0, None)), kept
def main(fs):
    X, M = load(torch.load(fs[0], weights_only=False)['side']); km = lambda q, K: ((q * K).sum((2, 3)) / K.sum((2, 3))).numpy()
    for f in fs:
        G = torch.load(f, weights_only=False); tr = G['train']; ink, bs = (2, (1, 1)) if G['mode'] == 'placebo' else (0, (1, 2)); net = Painter(); net.load_state_dict(G['net']); E = [[] for _ in range(5)]
        for a in range(0, len(tr), 8):
            i = tr[a:a + 8]
            for s_, (r, t) in ((ink, (0, None)), (1, (1, 3)), (2, (2, 4))):
                x, _, h, sd, _, _ = get(X, M, i, [s_] * len(i)); K = (sd <= 0)[:, None].float(); E[r].append(km(x, K)); t and E[t].append(km(paint(net, x, h, sd, 'const', u=extra(G, x, h, sd)), K))
        E = list(map(np.concatenate, E)); pl = M['place'][tr]; g = np.random.default_rng([850260, tr[0], G['mode'] == 'placebo']); one = np.ones(len(tr)); a, z = G['layers']; sd4 = lambda U: float(np.sqrt((U[a:z].mean(0) ** 2).sum()))
        C, kept = checked(E, pl, g); U = np.zeros((17, 17)); U[:, 0] = .4 * G['shift']
        w, V = np.linalg.eigh(np.cov(E[2].T) - np.cov(E[1].T)); null = V * np.sqrt(np.clip(w, 0, None)); print(os.path.basename(f), 'spread in the 4 layers: old rule', round(sd4(G.get('U_old', G['U'])), 3), '| old rule on bare against bare', round(sd4(null), 3), '| cross-checked', round(sd4(C), 3), '| set', round(sd4(U), 3), '| fine gain in them', round(float(torch.exp(net.tab[1, a:z, :4]).mean()), 3), '| average shift', round(float(G['shift'][a:z].mean()), 3), '| kept (size, se)', kept, '| total letter spread', round(float(E[0][:, a:z].mean(1).std()), 3), flush=True)
        G.setdefault('U_old', G['U']); G['U'] = U
        if not G.get('gain_back'): G['net']['tab'][1] = torch.log1p((torch.exp(G['net']['tab'][1]) - 1) / .76); G['gain_back'] = .76          # amendment 3, once
        torch.save(G, f)
def test():
    g = np.random.default_rng(3); n = 450; pl = np.repeat(np.arange(50), 9); C = np.linalg.cholesky(.09 * np.exp(-np.abs(np.subtract.outer(np.arange(17), np.arange(17))) / 4)); N = lambda: g.standard_normal((n, 17)) @ C.T; W = (g.standard_normal((50, 17)) @ C.T)[pl]; v = np.zeros(17); v[8:12] = 1; r = []
    for s in (0., .15): E = [W + N() + s * g.standard_normal((n, 1)) * v, W + N(), W + N()]; E += [E[1], E[2]]; U, k = checked(E, pl, g); q = float(np.sqrt((U[8:12].mean(0) ** 2).sum())); print('planted', s, 'found', round(q, 3)); r.append(q)
    ok = r[0] < .06 and r[1] < .20; print('PASS' if ok else 'FAIL', 'the estimate does not invent spread (none planted: under .06; .15 planted: under .20)'); return ok
if __name__ == '__main__': sys.exit(0 if test() else 1) if sys.argv[1] == 'test' else main(sys.argv[1:])

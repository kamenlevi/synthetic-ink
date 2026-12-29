"""
One number per statistic and crop = mean over layers 6..13 inside the outline (64 px box)."""
import sys; av = sys.argv[1:]; sys.argv = ['x', 'none']; H = 'LABS/seen/code/'; exec(open(H + 'cuts.py').read().split("if __name__ ==")[0]); LY = slice(6, 14)
NAMES = ['fine strength (under 2 px)', 'finest strength (under .7 px)', 'strength 2-4 px', 'peaks: kurtosis of the fine pattern', 'lean: skewness of the fine pattern', 'lock: fine with 2-4 px pattern', 'energy lies on the fibres\' edges', 'fine pattern linked to the next layer', '2-4 px pattern linked to the next layer', 'fine lines run on (coherence)', 'fine lines follow the coarse fibres', 'clumped: local strength varies', 'finest share of the fine pattern', 'steps: strongest 1 % of 1 px steps / usual step']
def stats(v, k):
    """v (17, 128, 128) grey, k the scored px (inside the 64 px box) -> the numbers above"""
    x = np.moveaxis(v, 0, -1)[20:108, 20:108, LY].astype(np.float32); m = k[20:108, 20:108]; b07, b2, b4 = g_(x, .7), g_(x, 2.), g_(x, 4.); f, ff, c_ = x - b2, x - b07, b2 - b4; z = lambda a: (lambda q: (q - q.mean(0)) / (q.std(0) + 1e-6))(a[m]); F, C_ = z(f), z(c_); sd = lambda a: a[m].std(0)
    gr = lambda a: np.stack(np.gradient(a, axis=(0, 1))); g1, g2 = gr(b07), gr(b2); E = np.sqrt(g_(f * f, 2.)); G = np.sqrt((g2 ** 2).sum(0)); J = lambda g, s: [g_(q, s) for q in (g[0] * g[0], g[1] * g[1], g[0] * g[1])]; a, b, c2 = J(g1, 2.); A, B_, C2_ = J(g2, 4.); co = np.sqrt((a - b) ** 2 + 4 * c2 ** 2) / (a + b + 1e-3); n1 = np.hypot(a - b, 2 * c2) + 1e-6; n2 = np.hypot(A - B_, 2 * C2_) + 1e-6; al = ((a - b) * (A - B_) + 4 * c2 * C2_) / n1 / n2
    st = np.abs(np.diff(x, axis=1))[m[:, 1:] & m[:, :-1]]; lk = lambda Q: float((Q[:, 1:] * Q[:, :-1]).mean())
    return np.array([np.log(sd(f)).mean(), np.log(sd(ff)).mean(), np.log(sd(c_)).mean(), np.log((F ** 4).mean(0)).mean(), (F ** 3).mean(), (F * C_).mean(), (z(np.log(E + 1e-3)) * z(np.log(G + 1e-3))).mean(), lk(F), lk(C_), co[m].mean(), al[m].mean(), np.log(E + 1e-3)[m].std(0).mean(), np.log(sd(ff) / sd(f)).mean(), np.log(np.quantile(st, .99, 0) / (st.mean(0) + 1e-6)).mean()], np.float32)
def measure(st, a, b):
    S = side(); q = tabs(); D = {}
    if st in ('r4', 'r5'): D['__name__'] = 'x'; sys.argv = ['x', 'none']; exec(open(H + dict(r4='probe.py', r5='disorder.py')[st]).read().rsplit('if __name__ ==', 1)[0], D)
    R = []; t0 = time.time()
    for i in S.J[a:b]:
        if st == 'letters': n, V, k = ['real', 'near', 'far1', 'far2'], S.x(i), (S.sd[i] <= 0) & BOX
        elif st in ('r1', 'r2'): n, V, _, k, *_ = crops(S, i, q, int(st[1])); keep = [j for j, x in enumerate(n) if not x.endswith('128')]; n, V = [n[j] for j in keep], V[keep]
        else: n, V, k, *_ = D['probes'](S, i, q)
        R.append([stats(v, k) for v in V])
    np.savez(f'{ROOT}/out/P_{st}_{a}.npz', names=np.array(n), r=np.array(R), idx=S.J[a:b], place=S.place[S.J[a:b]]); print(st, a, b, np.array(R).shape, f'{time.time() - t0:.0f} s', flush=True)
if __name__ == '__main__': measure(av[1], int(av[2]), int(av[3]))

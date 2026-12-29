""""""
import sys, json, hashlib; S0 = 'LABS/first_painters/'; sys.path.insert(0, f'{S0}/code/cgen4'); from dial import mv, law
CAL = sys.argv[1]; src = open(f'{S0}/code/cgen4/shapepower.py').read(); assert hashlib.md5(src.encode()).hexdigest() == '442a65e6e549f0118523000e4387c71c'; me = hashlib.md5(open(__file__, 'rb').read()).hexdigest(); exec(src[:src.index('\ndef looks(')].replace('__file__', f"'{S0}/code/cgen4/shapepower.py'")); J = json.load(open(CAL)); print('---- dialrule.py', me, '| calibration', hashlib.md5(open(CAL, 'rb').read()).hexdigest()); rg = np.random.default_rng(34)
def looks(k, n, a):
    o = []
    for _ in range(NL): t = bw(len(D), 1)[0] @ D; P = (shift(t, k) if k else t) + G['pooled'][rg.integers(0, len(G['pooled']), n)]; P = np.array([mv(x_, j) for x_, j in zip(P, law(0., a, rg, n))]); p, q = bw(n, NB) @ P, bw(len(D), NB) @ D; o.append((np.percentile(cc(p, q), 2.5), dist(P.mean(0), REF), np.abs(np.percentile(offset(p, q), [2.5, 97.5])).max()))
    return np.array(o)
for f, n in ((0, 22), (1, 22), (1, 12)):
    a = J['cells'][f'{f} PHerc0139']['a']; L = {k: looks(k, n, a) for k in (0, -3, 3)}; T = next((t for t in np.arange(.25, 6.01, .25) if (L[0][:, 2] <= t).mean() >= .8), None)
    if T is None: print(f"model {f}'s law (a {a:.2f}), {n} components: no T -> NOT RESOLVABLE", flush=True); continue
    d, al = {k: (v[:, 2] <= T).mean() for k, v in L.items()}, {k: ((v[:, 0] > 0) & (v[:, 1] <= LIM) & (v[:, 2] <= T)).mean() for k, v in L.items()}; print(f"model {f}'s law (a {a:.2f}), {n} components: T {T:.2f} | DEPTH passes: truth {d[0]:.3f}, -3 {d[-3]:.3f}, +3 {d[3]:.3f} | all three bars: truth {al[0]:.3f}, -3 {al[-3]:.3f}, +3 {al[3]:.3f} -> {'RESOLVABLE' if d[-3] <= .2 and d[3] <= .2 else 'NOT RESOLVABLE'}", flush=True)

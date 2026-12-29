"""the judge the test rules, the T rule for DEPTH, painter-independent. Reference, offset estimator (step .25 within +-6, edge values held), residual spread (pooled) and joint bootstrap (1,000) unchanged: shapepower.py 442a65e6's code. 400 looks per cell. Computes NO painter's pass rate.
TRUTH: each look paints a place-bootstrap redraw of the reference + component residuals. Controls: the same, the redraw shifted 3 layers, both ways (edge values held). T = the smallest value on the .25 grid at which TRUTH passes DEPTH (95 % CI of the offset inside +-T) in >= 80 % of looks. RESOLVABLE only if both controls fail DEPTH at that T in >= 80 %.
DECIDES: V2's 0139 structure, full halo, 22 components; 12 components = (b2)'s held-out minimum. Report-only: 10 and 15 components; TRUTH shifted 1, 1.5, 2 layers; share passing all three bars (corr CI low > 0, distance <= P95) at T; a second seed."""
S0 = 'LABS/first_painters/'; src = open(f'{S0}/code/cgen4/shapepower.py').read(); import hashlib; assert hashlib.md5(src.encode()).hexdigest() == '442a65e6e549f0118523000e4387c71c'; me = hashlib.md5(open(__file__, 'rb').read()).hexdigest(); exec(src[:src.index('\ndef looks(')].replace('__file__', f"'{S0}/code/cgen4/shapepower.py'")); print('---- truthrule.py', me)
def looks(k, n):
    o = []
    for _ in range(NL): t = bw(len(D), 1)[0] @ D; P = (shift(t, k) if k else t) + G['pooled'][rg.integers(0, len(G['pooled']), n)]; p, q = bw(n, NB) @ P, bw(len(D), NB) @ D; o.append((np.percentile(cc(p, q), 2.5), dist(P.mean(0), REF), np.abs(np.percentile(offset(p, q), [2.5, 97.5])).max()))
    return np.array(o)
for seed, tag in ((32, ''), (33, 'REPORT-ONLY second seed: ')):
    rg = np.random.default_rng(seed)
    for n, nm in ((22, "V2's 0139"), (12, '(b2) held-out')) + (((10, 'report-only'), (15, 'report-only')) if not tag else ()):
        L = {k: looks(k, n) for k in ((0, -3, 3) if tag else (0, -3, 3, -1, 1, -1.5, 1.5, -2, 2))}; T = next((t for t in np.arange(.25, 6.01, .25) if (L[0][:, 2] <= t).mean() >= .8), None)
        if T is None: print(f'{tag}{nm}, {n} components: no T -> NOT RESOLVABLE', flush=True); continue
        p = {k: (v[:, 2] <= T).mean() for k, v in L.items()}; a = {k: ((v[:, 0] > 0) & (v[:, 1] <= LIM) & (v[:, 2] <= T)).mean() for k, v in L.items()}
        print(f"{tag}{nm}, {n} components: T {T:.2f} | DEPTH passes: " + ', '.join(f"{'truth' if k == 0 else f'{k:+g} layers'} {v:.3f}" for k, v in p.items()) + ' | all three bars: ' + ', '.join(f'{k:+g} {v:.2f}' for k, v in a.items()) + f" | truth one step lower {(L[0][:, 2] <= T - .25).mean():.3f} -> {'RESOLVABLE' if p[-3] <= .2 and p[3] <= .2 else 'NOT RESOLVABLE'}", flush=True)

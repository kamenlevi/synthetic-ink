"""Power of A3's step 3d, computed BEFORE any 3d run is read. Uses only: A2's opened runs (noise), the 33 windows' letter list (labels), made-up readers, and flags3.py's own scoring (reader(), check()'s two conditions). Opens no A3 run.
"""
import sys, os, json, pickle, collections; ARG = sys.argv[1:]; S = 'LABS/first_painters/'; sys.argv = ['read_a2.py', 'none']; sys.path[:0] = [f'{S}/code/proxy4', f'{S}/code/proxy2', f'{S}/code/proxy']
import numpy as np, flags3 as F, real3; import analyze as an
NS = int(ARG[1]) if len(ARG) > 1 else 600; CELLS = ('0A', '0B', '1A', '1B'); J = real3.sel(f'{S}/data/proxy4/LIST_ea1.json'); W33 = sorted(J['windows']); cuts = F.px.CUTS; binof = lambda t: (t >= cuts[0]).astype(int) + (t >= cuts[1]).astype(int)
comp = json.load(open(f'{S}/data/SURFCOMP_240.json')); PL = json.load(open(f'{S}/data/proxy/cgen4/PLAN.json')); WC, WR = (json.load(open(f'{S}/data/{n}.json'))['proxy'] for n in ('WINCLEAN_1215', 'WINCLEAN_REV_1215')); drop = {c: {w for w, v in WC[f'{c}_win']['test_vs_plant'].items() if v >= .01} | {w for w, v in WR[c].items() if v >= .01} for c in PL['cells']}      # the test windows A2's own read left out
def a2(net, arm):
    """-> per cell: comp id, window, bin of each letter, gains (3 seeds, letters)"""
    o = []
    for c in CELLS:
        z = [np.load(f'{S}/data/proxy/cgen4/runs/a2{net}_A/{arm}__{c}__n100__s{s}.npz') for s in (1, 2, 3)]; assert all((q['u_win'] == z[0]['u_win']).all() for q in z); w = np.array([str(x) for x in z[0]['wins']])[z[0]['u_win']]; k = np.array([x in comp and (arm != 'REAL' or x not in drop[c]) for x in w]); o.append((np.array([comp[x] for x in w[k]]), w[k], binof(z[0]['u_tmed'])[k], np.stack([(q['u_auc'] - q['u_auc0'])[k] for q in z])))
    return o
def moments(D, D2=None):
    """variance parts by pair products after removing each bin's mean. D2: the same letters read by another reader (pairing between two kinds of reader)"""
    V = collections.defaultdict(lambda: [0., 0.]); mu = {b: np.concatenate([x[:, g == b] for _, _, g, x in D], 1).mean() for b in range(3)}; mu2 = mu if D2 is None else {b: np.concatenate([x[:, g == b] for _, _, g, x in D2], 1).mean() for b in range(3)}
    for i, (c, w, b, x) in enumerate(D):
        a = x - np.array([mu[q] for q in b]); e = a if D2 is None else D2[i][3] - np.array([mu2[q] for q in b]); same_w = w[:, None] == w[None]; same_c = c[:, None] == c[None]; I = np.eye(len(c), dtype=bool)
        for s in range(3):
            for t in range(3):
                A = a[s][:, None] * e[t][None]; r = 'run' if s == t and D2 is None else 'x'
                for n, m in (('letter', I), ('window', same_w & ~I), ('comp', same_c & ~same_w)): V[n, r][0] += A[m].sum(); V[n, r][1] += m.sum()
    v = {k: a / max(n, 1) for k, (a, n) in V.items()}; c = max(v['comp', 'x'], 0); w = max(v['window', 'x'] - c, 0); l = max(v['letter', 'x'] - c - w, 0); o = dict(c=c, w=w, l=l)
    if D2 is None: o['rw'] = max(v['window', 'run'] - v['window', 'x'], 0); o['rl'] = max(v['letter', 'run'] - v['letter', 'x'] - o['rw'], 0)
    return {k: float(np.sqrt(q)) for k, q in o.items()}
def own(net):
    """A2 readers on their own training windows (level ~+.2): the windows differ by seed, so each run is taken alone; stands in for the noise of a reader that reads WELL"""
    V = []
    for s in (1, 2, 3):
        D = []
        for c in CELLS: z = np.load(f'{S}/data/proxy/cgen4/runs/a2{net}_A/TRAINWIN__{c}__n100__s{s}.npz'); w = np.array([str(x) for x in z['wins']])[z['u_win']]; k = np.array([x in comp for x in w]); D.append((np.array([comp[x] for x in w[k]]), w[k], binof(z['u_tmed'])[k], (z['u_auc'] - z['u_auc0'])[k]))
        mu = {b: np.concatenate([x[g == b] for _, _, g, x in D]).mean() for b in range(3)}; T = {}
        for c, w, b, x in D:
            e = x - np.array([mu[q] for q in b]); P = e[:, None] * e[None]; sw = w[:, None] == w[None]; sc = c[:, None] == c[None]; I = np.eye(len(c), dtype=bool)
            for n, m in (('l', I), ('w', sw & ~I), ('c', sc & ~sw)): a, q = T.get(n, (0., 0)); T[n] = a + P[m].sum(), q + m.sum()
        v = {k: a / max(q, 1) for k, (a, q) in T.items()}; c = max(v['c'], 0); w = max(v['w'] - c, 0); V.append((c, w, max(v['l'] - c - w, 0)))
    c, w, l = np.mean(V, 0); return dict(c=float(np.sqrt(c)), w=float(np.sqrt(w)), l=float(np.sqrt(l)), rw=0., rl=0.)
def letters():
    T = pickle.load(open(f'{S}/data/night/macL/w_r/units_s.pkl', 'rb')) if os.path.exists(f'{S}/data/night/macL/w_r/units_s.pkl') else pickle.load(open('TMP', 'rb')); u, t = [], []
    for i, n in enumerate(W33):
        q = T.get(n)
        if q is not None: u += [i] * q['n']; t += list(q['tmed'])
    return np.array(u), np.array(t, float)
U, TM = letters(); CO = np.array([J['windows'][n]['comp'] for n in W33]); cid = np.unique(CO, return_inverse=True)[1]
def world(rng, sg, rho, cells, seeds):
    """one made-up set of 3d runs with true level 0 and true difference 0; R and R25 share the part rho of every shared effect"""
    nw, nl = len(W33), len(U); mk = lambda: (rng.normal(0, sg['c'], cid.max() + 1)[cid][U] + rng.normal(0, sg['w'], nw)[U] + rng.normal(0, sg['l'], nl)); B = mk(); X = {a: np.sqrt(rho) * B + np.sqrt(1 - rho) * mk() for a in ('R', 'R25')}; R = {}
    for a in X:
        for c in cells:
            for s in seeds: R['HS', a, c, s] = dict(u_win=U, u_tmed=TM, u_auc=.5 + X[a] + rng.normal(0, sg['rw'], nw)[U] + rng.normal(0, sg['rl'], nl), u_auc0=np.full(nl, .5), wins=np.array(W33))
    return R
def sims(sg, rho, n, cells=('0B', '1B'), seeds=(11, 12, 13), seed=0):
    o = []
    for i in range(n): E = F.reader(world(np.random.default_rng([seed, i]), sg, rho, cells, seeds), J, cells); g = lambda a: E.gain(f'HS_{a}', 0, F.ALL); l, d = E.ci(g('R')), E.ci(g('R') - g('R25')); o.append((l['v'], l['lb'], l['se'], d['v'], d['lb'], d['se']))
    return np.array(o)
if __name__ == '__main__':
    out = {}; print('letters on the 33:', len(U), 'per bin', np.bincount(binof(TM)).tolist(), '| components with a letter', len(set(CO[U])))
    N = {}
    for net in 'SL':
        for arm in ('REAL',): D = a2(net, arm); N[net, arm] = moments(D); print(f'noise, A2 network {net}, {"unseen papyrus" if arm == "REAL" else "own windows":14s}', {k: round(v, 3) for k, v in N[net, arm].items()}, '| letters', sum(len(x[0]) for x in D), 'components', len({q for x in D for q in x[0]}))
    for net in 'SL': N[net, 'TRAINWIN'] = own(net); print(f'noise, A2 network {net}, own windows, one run at a time (run noise inside)', {k: round(v, 3) for k, v in N[net, 'TRAINWIN'].items()})
    DS, DL = a2('S', 'REAL'), a2('L', 'REAL'); X = moments(DS, DL); sh = lambda q: sum(q[k] ** 2 for k in 'cwl'); rho = min(1., sh(X) / np.sqrt(sh(N['S', 'REAL']) * sh(N['L', 'REAL']))); print('shared part between networks S and L on the same letters: ', round(rho, 2)); out['noise'] = {f'{a}_{b}': v for (a, b), v in N.items()}; out['rho_S_L'] = rho
    # ---- does the model reproduce A2's own error bar? bins mixed, network S, A2's layout
    import read_a2 as RA; PP = RA.px.load_plan(f'{S}/data/proxy/cgen4'); RA.prepare(PP); E = RA.get(PP, 'S', (100,)); r = E.ci(E.gain('REAL', 100, F.ALL)); print(f"A2, network S, bins mixed: level {r['v']:+.3f}, standard error {r['se']:.4f}, lower bound {r['lb']:+.3f}"); out['a2_S_mixed'] = {k: r[k] for k in ('v', 'se', 'lb')}
    E = RA.get(PP, 'L', (100,)); r = E.ci(E.gain('REAL', 100, F.ALL)); print(f"A2, network L, bins mixed: level {r['v']:+.3f}, standard error {r['se']:.4f}"); out['a2_L_mixed'] = {k: r[k] for k in ('v', 'se', 'lb')}
    # ---- model check: A2's own layout with made-up gains from the estimated noise (no true effect); its error bar must come out like A2's
    for net in 'SL':
        R0 = {k: v for k, v in an.load(PP, f'a2{net}_A').items() if k[0] == 'REAL' and k[2] == 100}; q = []
        for i in range(60):
            rng = np.random.default_rng([77, i]); sg = N[net, 'REAL']; gc = {g: rng.normal(0, sg['c']) for g in set(comp.values())}; T = {}
            for c in CELLS:
                w = np.array([str(x) for x in R0['REAL', c, 100, 1]['wins']])[R0['REAL', c, 100, 1]['u_win']]; uw, wi = np.unique(w, return_inverse=True); base = np.array([gc[comp[x]] if x in comp else 0. for x in w]) + rng.normal(0, sg['w'], len(uw))[wi] + rng.normal(0, sg['l'], len(w))
                for z in (1, 2, 3): r = dict(R0['REAL', c, 100, z]); r['u_auc'] = .5 + base + rng.normal(0, sg['rw'], len(uw))[wi] + rng.normal(0, sg['rl'], len(w)); r['u_auc0'] = np.full(len(w), .5); T['REAL', c, 100, z] = r
            e = an.Read(PP, T); q.append(e.ci(e.gain('REAL', 100, F.ALL))['se'])
        out[f'model_check_{net}'] = dict(model_se=float(np.mean(q)), real_se=out[f'a2_{net}_mixed']['se']); print(f"MODEL CHECK, A2's layout, network {net}: standard error from the model {np.mean(q):.4f}, in A2 itself {out[f'a2_{net}_mixed']['se']:.4f}")
    # ---- 3d, as filed
    import time; SC = {'A2 noise, network S': (N['S', 'REAL'], rho), 'A2 noise, network L': (N['L', 'REAL'], rho), 'A2 noise, R and R25 half alike': (N['S', 'REAL'], .5), 'noise of a reader at +.2': (N['S', 'TRAINWIN'], rho)}; LV = (0, .03, .05, .07, .08, .09, .10, .12, .15, .20); DV = (0, .02, .03, .04, .05, .06, .08, .10); out['3d'] = {}
    for name, (sg, rh) in SC.items():
        t = time.time(); Q = sims(sg, rh, NS); lb, dl = Q[:, 1], Q[:, 4]; pl = {m: float((m + lb > F.USE).mean()) for m in LV}; pm = {d: float((d + dl > 0).mean()) for d in DV}; need_l = float(F.USE - np.percentile(lb, 20)); need_d = float(-np.percentile(dl, 20)); out['3d'][name] = dict(se_level=float(Q[:, 2].mean()), real_sd_level=float(Q[:, 0].std()), se_more=float(Q[:, 5].mean()), real_sd_more=float(Q[:, 3].std()), pass_level=pl, pass_more=pm, level_for_80=need_l, more_for_80=need_d, both={f'{m}|{d}': float(((m + lb > F.USE) & (d + dl > 0)).mean()) for m in LV for d in DV})
        print(f"== {name} ({time.time() - t:.0f} s, {NS} made-up sets) | level: SE {Q[:, 2].mean():.4f}, true scatter {Q[:, 0].std():.4f}, 80 % chance needs {need_l:+.3f} | R - R25: SE {Q[:, 5].mean():.4f}, true scatter {Q[:, 3].std():.4f}, 80 % needs {need_d:+.3f}"); print('   level passes :', {k: round(v, 2) for k, v in pl.items()}); print('   R - R25 passes:', {k: round(v, 2) for k, v in pm.items()})
    # ---- rules on made-up readers. Nothing here comes from a 3d run
    KIND = {'useless: level 0, no use of more ink': (0, 0), 'like A2: level .04, use .01': (.04, .01), 'reads, but more ink does not help it: .10, 0': (.10, 0), 'modest: .07, use .03': (.07, .03), 'good: .10, use .04': (.10, .04), 'very good: .15, use .06': (.15, .06)}
    RULE = {'A filed: level lower bound > .05': lambda v, lb: lb > .05, 'B level lower bound > 0': lambda v, lb: lb > 0, 'C level lower bound > 0 AND level itself >= .05': lambda v, lb: (lb > 0) & (v >= .05), 'D lower bound > .02': lambda v, lb: lb > .02}; out['rules'] = {}
    for tag, sg, rh, se in (('filed size, R / R25 alike', N['S', 'REAL'], rho, (11, 12, 13)), ('filed size, R / R25 half alike', N['S', 'REAL'], .5, (11, 12, 13)), ('5 seeds instead of 3, half alike', N['S', 'REAL'], .5, (11, 12, 13, 14, 15))):
        Q = sims(sg, rh, NS, seeds=se, seed=9); print(f'-- {tag}: level SE {Q[:, 2].mean():.4f}, R - R25 SE {Q[:, 5].mean():.4f}. Chance of PASS (level rule AND R - R25 lower bound > 0):'); out['rules'][tag] = {}
        for kn, (m, d) in KIND.items(): r = {rn: float((f(Q[:, 0] + m, Q[:, 1] + m) & (Q[:, 4] + d > 0)).mean()) for rn, f in RULE.items()}; out['rules'][tag][kn] = r; print(f'   {kn:46s}', ' '.join(f'{k[0]} {v:.2f}' for k, v in r.items()))
    json.dump(out, open(ARG[0], 'w'), indent=1, default=float)

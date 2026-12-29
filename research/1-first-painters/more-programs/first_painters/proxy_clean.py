"""Stage 1 of the payoff proxy on SURFACE-CLEAN test windows (the judge the test rules). Rules, score and code of code/proxy/analyze.py efe72f1f are used unchanged; only two things are replaced:
1. test windows with >= 1 % of their surface within 4 vox of any PLANTING window of their cell are dropped (data/WINCLEAN_1215.json, proxy *_win test_vs_plant). REAL and NULL_tp use no generator, so nothing else can leak.
2. the bootstrap unit is a surface component of the 240 windows (>= 1 %, chained; data/SURFCOMP_240.json), resampled over all cells together, because a component can sit in two cells.
The 'null learned its own task' line has no window index in the records: it stays on ALL windows, its group mapped to the component holding most of that group's windows (report-only).
"""
import sys, json, collections, os; S = 'LABS/first_painters/'; sys.path.insert(0, f'{S}/code/proxy'); sys.path.insert(0, f'{S}/code'); cmd = sys.argv[1]
import numpy as np
CF = f'{S}/data/SURFCOMP_240.json'; D = f'{S}/data/proxy/cgen4'
if cmd == 'comps':
    sys.argv = ['x', 'LABS/TUNERS/data', '/dev/null']; import winclean as w
    L = sorted(w.W); ix = {n: i for i, n in enumerate(L)}; of = {(w.key(n), w.cid[n]): n for n in L}; par = list(range(len(L)))
    def root(i):
        while par[i] != i: i = par[i]
        return i
    for n in L:
        h = w.H[w.key(n)]; i = w.cid[n]; q = h['hits'][h['st'][i]:h['st'][i + 1]]
        for c in np.unique(q[:, 2]) if len(q) else ():
            m = of.get((w.key(n), int(c)))
            if m and len(np.unique(q[q[:, 2] == c, 1])) / h['npt'][i] >= .01: par[root(ix[n])] = root(ix[m])
    seg0 = {}                                                                        # windows of one segment always stay together: adjacent windows share letters and papyrus at their border
    for n in L: s = w.W[n]['seg']; seg0.setdefault(s, n); par[root(ix[n])] = root(ix[seg0[s]])
    r = {n: root(ix[n]) for n in L}; ids = {v: k for k, v in enumerate(sorted(set(r.values())))}; json.dump({n: ids[v] for n, v in r.items()}, open(CF, 'w')); print('components', len(ids), sorted(collections.Counter(r.values()).values(), reverse=True)); sys.exit()
import analyze as an, px
P = px.load_plan(D); tab0, cnt0 = an.tab, an.counts
def patch(comp, drop):
    K = max(comp.values()) + 1
    def tab(R, arm, n, s, cells, what):
        M = np.zeros((K, 3)); N = np.zeros((K, 3))
        for c in cells:
            r = R[arm, c, n, s]; W = [str(x) for x in r['wins']]; gw = np.array([comp[x] for x in W]); ok = np.array([x not in drop[c] for x in W])
            if what[0] == 'w': v, gi, b, k = r[what], gw, np.zeros(len(W), int), ok
            elif what[0] == 'e':
                f, q = what[2:].rsplit('_', 1); v = r[f'e_{f}_{q}']; mg = {g: collections.Counter(comp[x] for x in W if px.GROUP[seg(x)] == str(g)) for g in r['groups']}; gi = np.array([mg[r['groups'][j]].most_common(1)[0][0] for j in r[f'e_{f}_g']]); b = r[f'e_{f}_s']; k = np.ones(len(v), bool)
            else: v = (r[dict(u_leg='u_r05', u_leg0='u_r0')[what]] >= .7).astype(float) if what[:5] == 'u_leg' else r[what]; gi = gw[r['u_win']]; k = ok[r['u_win']]; b = (r['u_tmed'] >= px.CUTS[0]).astype(int) + (r['u_tmed'] >= px.CUTS[1])
            np.add.at(M, (gi[k], b[k]), v[k]); np.add.at(N, (gi[k], b[k]), 1)
        return M / np.maximum(N, 1), N
    def counts(P_, cells, B=an.NB):
        g = np.unique(list(comp.values())); rng = np.random.default_rng(5); C = np.zeros((B + 1, K)); C[0, g] = 1; np.add.at(C, (np.arange(1, B + 1)[:, None], g[rng.integers(0, len(g), (B, len(g)))]), 1); return C
    an.tab, an.counts = tab, counts
_man = {w['win']: w['seg'] for w in json.load(open(f'{px.PK}/MANIFEST.json'))['windows']}; seg = lambda n: _man[n]
if cmd == 'selftest':
    R = an.load(P, 'ladder_A'); cells = list(P['cells']); patch({n: an.GI[px.GROUP[seg(n)]] for n in _man}, {c: set() for c in cells}); n_ = 0
    for (arm, c, n, s) in R:
        if c != cells[0]: continue
        for what in ('u_auc', 'u_auc0', 'u_r05', 'u_leg', 'w_blob'):
            (a, b), (x, y) = tab0(R, arm, n, s, cells, what), an.tab(R, arm, n, s, cells, what); assert np.allclose(a, x) and np.array_equal(b, y), what; n_ += 1
    print('OK', n_, 'tables equal; no score printed')
if cmd == 'stage1':
    J = json.load(open(f'{S}/data/WINCLEAN_1215.json'))['proxy']; drop = {c: {w for w, v in J[f'{c}_win']['test_vs_plant'].items() if v >= .01} for c in P['cells']}; comp = json.load(open(CF)); kept = {n for c, q in P['split']['cells'].items() for n in _man if seg(n) in q['test_segs'] and n not in drop[c]}
    print('dropped windows', {c: len(v) for c, v in drop.items()}, '| surface components kept, G =', len({comp[n] for n in kept})); patch(comp, drop); an.stage1(P, sys.argv[2])

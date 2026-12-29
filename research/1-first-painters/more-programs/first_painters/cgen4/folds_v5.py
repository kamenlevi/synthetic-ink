"""cgen v5 folds from measured surface overlap (the judge the test rulesa-1c, (13), (14)). GEOMETRY and letter counts only: opens no CT, label, map, DEV or reserve data. Output is a DRAFT; the coordinator freezes it.
Pool: D1 windows of pack_v1 with max(DEV, TEST) < .01 in V5_SUPPLY.json, plus (--fresh SPLIT.json) the windows TUNERS marks part == TRAIN. Guards for fresh windows, both directions, < 1 %: TEST windows, every grid window of the 10 DEV
segments, the 34 reserve windows, the fresh common TEST windows, the 17 extra TEST windows of the test rules (OPTIONB.json); never on a reserve segment. D1 windows are checked against the fresh TEST windows and the 17 too.
Units = windows fused at pair share >= --thr (5 %, either direction), or touching on the same segment (grid neighbours, corners included) when one of the two is fresh, or in the same unit of TUNERS's locked split (its PHerc0814 unit of 56 windows stays whole). A unit never spans two folds;
halves and the inner set may cut TUNERS's units, still at < 1 % across the cut. Mask: for a fresh window, the sides TUNERS lists in touch_D1 / touch_listed lose 128 px (a corner: 128 x 128); the pack builder must treat them as not papyrus.
Split: --draws seeded assignments of units; for each, boundary windows are dropped greedily until every window has < 1 % of its surface in the UNION of the other part, both directions; the best draw balances strong, then mid, then faint, windows and
scrolls, counted AFTER the drops. The same routine makes, inside each fold, two halves (payoff proxy) and an inner set (w is chosen there; ~12 % of mid + strong letters). G printed for a part = surface components chained at >= 1 % (the test rulesc), the bootstrap units.
Drops for the halves or the inner set do not remove a window from the fold.
"""
import sys, os, re, ast, json, argparse, collections; H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, 'LABS/TUNERS/code']; import numpy as np, cg4; from winleak import Leak; m5 = cg4.md5f
S = os.path.dirname(os.path.dirname(H)); A8 = 'LABS/READERWORK/ds'; FG = 'LABS/TUNERS'; R2 = 'LABS/checks/work/out/reserve_1215/LIST_92d.txt'; BINS = cg4.BINS; SEED = 20261215; SCR = ('PHerc0139', 'PHerc0814', 'PHerc0500P2')
a = argparse.ArgumentParser(); a.add_argument('out'); a.add_argument('--fresh'); a.add_argument('--thr', type=float, default=.05); a.add_argument('--draws', type=int, default=4000); a.add_argument('--free_units', action='store_true', help='comparison only: cut TUNERS units'); a = a.parse_args(); assert 'DRAFT' in os.path.basename(a.out)
pin = {f'{FG}/data/WINHITS_00P2.npz': '91f55928', f'{FG}/data/WINHITS_0139.npz': '8d119b5d', f'{FG}/data/WINHITS_0814.npz': 'd9800b1b', f'{FG}/code/winleak.py': '22296bac', f'{A8}/LIST_b0c.json': '1da6cdbc', R2: 'fed8f5a6', f'{A8}/armd/OPTIONB.json': 'acf12f4f', f'{FG}/data/proxy_win/MANIFEST.json': '837d71b5', f'{S}/data/cgen4/pack_v1/MANIFEST.json': '3765f9eb'}; got = {p: m5(p) for p in pin}; assert all(got[p].startswith(v) for p, v in pin.items()), got
RES = {s for v in json.load(open(f'{A8}/LIST_b0c.json'))['reserved'].values() for s in v}; DEV = set(ast.literal_eval(re.search(r'DEVSEGS\s*=\s*(\{[^}]*\})', open(f'{A8}/d1_fetch.py').read(), re.S).group(1))); assert len(RES) == 15 and len(DEV) == 10; L = {s: Leak(s) for s in SCR}
SUP = json.load(open(f'{S}/data/V5_SUPPLY.json')); cnt = collections.defaultdict(collections.Counter); bank = json.load(open(f'{S}/code/proxy/cfg_tp_NULL.json'))['bank'] + '/INDEX.json'
for q in json.load(open(bank))['items']: cnt[q['win']][q['strength']] += 1
W = [dict(win=w['win'], sample=w['sample'], seg=w['seg'], y0=w['y0'], x0=w['x0'], src='D1', n=[cnt[w['win']][b] for b in BINS]) for w in json.load(open(f'{S}/data/cgen4/pack_v1/MANIFEST.json'))['windows']]; n0 = len(W); W = [w for w in W if max(SUP[w['win']]['DEV'], SUP[w['win']]['TEST']) < .01]; out = dict(D1_not_clean_of_DEV_TEST=n0 - len(W)); K = lambda w: (w['seg'], w['y0'], w['x0'])
def near(w, T):
    """largest of: share of w in the union of T; share of any T window in w. T = (seg, y0, x0) on w's scroll"""
    l = L[w['sample']]; T = [t for t in T if t in l.id]; return max([float(np.nan_to_num(l.share(K(w), T)))] + [float(np.nan_to_num(l.share(t, [K(w)]))) for t in T]) if T else 0.
TE = []
for f in 'AB':
    for q in open(f'{A8}/TEST_WINDOWS_{f}.txt'): n, y, x = q.split(); TE.append((n[3:].rsplit('_W', 1)[0].split('_')[-1][:14], int(y), int(x)))
R34 = [(s, int(y), int(x)) for _, s, y, x in (q.split() for q in open(R2) if q.strip())]; assert len(R34) == 34 and {r[0] for r in R34} <= RES; FT = []; fr = []
OB = [(w['seg'], int(w['y0']), int(w['x0'])) for w in json.load(open(f'{A8}/armd/OPTIONB.json'))['rows']]; assert len(OB) == 17 and all(any(o in L[s].id for s in SCR) for o in OB); ob = {w['win']: round(near(w, OB), 4) for w in W}; out['D1_touching_OPTIONB'] = {w: v for w, v in ob.items() if v >= .01}; W = [w for w in W if ob[w['win']] < .01]; print('17 extra TEST windows (the test rules): largest share with a D1 window, either direction', max(ob.values()), '| dropped', out['D1_touching_OPTIONB'])
if a.fresh:
    assert m5(a.fresh) == '04d3afa8790fbd696d191a317fb468b3', 'not the split the checker locked at 13:35'; F = json.load(open(a.fresh))['windows']; FT = [K(w) for w in F if w['part'] == 'TEST']; D1k = {K(w) for w in W}
    fr = [dict(win=w['name'], sample=w['sample'], seg=w['seg'], y0=w['y0'], x0=w['x0'], src='fresh', unit=w['unit'], mask=sorted(set(w['touch_D1']) | set(w['touch_listed'])), n=[w['units'][b] for b in BINS]) for w in F if w['part'] == 'TRAIN']; assert not [w for w in fr if K(w) in D1k or w['seg'] in RES | DEV]
    g = {w['win']: dict(TEST=near(w, TE), DEV=near(w, [t for t in L[w['sample']].id if t[0] in DEV]), RES34=near(w, R34), FRESH_TEST=near(w, FT), OPTIONB=near(w, OB)) for w in fr}; bad = {w: v for w, v in g.items() if max(v.values()) >= .01}; out['fresh_rejected'] = bad; fr = [w for w in fr if w['win'] not in bad]; print('fresh TRAIN windows: largest share with the 17 extra TEST windows', max(v['OPTIONB'] for v in g.values())); print('fresh TRAIN windows kept', len(fr), 'rejected', bad)
    b2 = {w['win']: round(near(w, FT), 4) for w in W}; b2 = {w: v for w, v in b2.items() if v >= .01}; out['D1_touching_fresh_TEST'] = b2; W = [w for w in W if w['win'] not in b2]; print('D1 windows dropped for touching the fresh TEST set', b2)
W += fr; N = len(W); assert len({w['win'] for w in W}) == N == len({(w['sample'],) + K(w) for w in W})
tr = {'%s %d %d' % t: max(v) for t in R34 if (v := [near(w, [t]) for w in W if t in L[w['sample']].id]) and max(v) >= .01}; out['reserve_windows_touched'] = tr; print('windows in the pool', N, 'D1', N - len(fr), 'fresh', len(fr), '| of the 34 reserve windows touched at >= 1 %:', tr or 'none')
P = [[None] * N for _ in range(N)]; NP = np.zeros(N); X = np.zeros((N, N)); pts = []                              # pts[i] = (point ids, node ids) of i's hits on pool windows
for sc in SCR:
    l = L[sc]; ix = [i for i in range(N) if W[i]['sample'] == sc]; nd = np.full(len(l.cells), -1)
    for i in ix: nd[l.id[K(W[i])]] = i
    for i in ix: c = l.id[K(W[i])]; h = l.h[l.ptr[c]:l.ptr[c + 1]]; k = nd[h[:, 2]]; o = (k >= 0) & (k != i); NP[i] = l.npt[c]; W[i]['_h'] = np.unique(np.c_[h[o, 1], k[o]], axis=0); X[i] = np.bincount(W[i]['_h'][:, 1].astype(int), minlength=N) / l.npt[c]
assert (NP > 0).all()
def leak(ix, side):
    """share of each window of ix in the union of the windows of ix on another side"""
    s = np.full(N, -9); s[ix] = side; r = np.zeros(N)
    for i in ix: h = W[i]['_h']; q = s[h[:, 1].astype(int)]; r[i] = len(np.unique(h[(q != -9) & (q != s[i]), 0])) / NP[i]
    return r
def units(ix, fuse_touch=True, thr=None, forge=False):
    thr = a.thr if thr is None else thr
    p = {i: i for i in ix}
    def f(u):
        while p[u] != u: u = p[u]
        return u
    for u in ix:
        for v in ix:
            t = fuse_touch and 'fresh' in (W[u]['src'], W[v]['src']) and W[u]['sample'] == W[v]['sample'] and W[u]['seg'] == W[v]['seg'] and max(abs(W[u]['y0'] - W[v]['y0']), abs(W[u]['x0'] - W[v]['x0'])) <= 1024
            t = t or (forge and not a.free_units and W[u].get('unit') is not None and W[u].get('unit') == W[v].get('unit'))
            if u < v and (max(X[u, v], X[v, u]) >= thr or t): p[f(u)] = f(v)
    g = collections.defaultdict(list); [g[f(i)].append(i) for i in ix]; return sorted(g.values(), key=lambda q: (-len(q), q))
CT = np.array([w['n'] for w in W], float); VAL = CT @ np.array([1, 3, 12.]) + 2; CF = np.maximum(X, X.T) >= .01; SM = np.array([[w['sample'] == s for s in SCR] for w in W], float)
def prune(ix, side):
    """drop boundary windows (cheapest per conflict solved) until every window is < 1 % against the other side's union"""
    ix = np.array(ix); side = np.array(side); C = CF[np.ix_(ix, ix)] & (side[:, None] != side[None]); on = np.ones(len(ix), bool)
    while (d := (C & on[:, None] & on[None]).sum(1)).any(): on[np.argmax(np.where(d > 0, d / VAL[ix], -1))] = False
    while True:
        k = ix[on]; v = leak(k, side[on]) >= .01
        if not v.any(): return k, side[on]
        j = min(np.flatnonzero(v), key=lambda i: VAL[i]); on[np.flatnonzero(ix == j)[0]] = False
def split(ix, tag, share=.5, forge=False):
    U = units(ix, forge=forge); rg = np.random.default_rng([SEED, tag]); best = None; T = CT[ix].sum(0); Ts = SM[ix].sum(0); conf = np.array([[CF[np.ix_(p, q)].any() for q in U] for p in U])
    for _ in range(a.draws):
        z = (rg.random(len(U)) < share).astype(int); ii = [i for u in U for i in u]; sd = [int(z[k]) for k, u in enumerate(U) for _ in u]; k_, s_ = prune(ii, sd) if conf.any() else (np.array(ii), np.array(sd)); q = [k_[s_ == s] for s in (0, 1)]
        if not len(q[0]) or not len(q[1]): continue
        want = np.array([1 - share, share]); d = lambda M, t: np.abs(np.array([M[i].sum(0) for i in q]) - want[:, None] * t).sum(0) / np.maximum(t, 1); e = d(CT, T); v = 8 * e[2] + 4 * e[1] + e[0] + abs(len(q[1]) - share * len(ix)) / len(ix) + .5 * (d(SM, Ts) * (Ts > 0)).sum() / max((Ts > 0).sum(), 1)
        if best is None or v < best[0]: best = (v, q, U)
    v, q, U = best; assert leak(np.r_[q[0], q[1]], np.r_[np.zeros(len(q[0])), np.ones(len(q[1]))]).max() < .01; return q, U
def show(nm, ix): c = CT[ix].astype(int).sum(0); u = units(list(ix), False, .01); r = dict(windows=len(ix), G=len(u), G_strong=sum(bool(CT[q][:, 2].sum() > 0) for q in u), letters=dict(zip(BINS, map(int, c))), D1=sum(W[i]['src'] == 'D1' for i in ix), scrolls={s: int(SM[ix][:, k].sum()) for k, s in enumerate(SCR)}); print(f'{nm:24s}', r); return r
al = list(range(N)); U = units(al, forge=True); print('units at pair share >=', a.thr, ':', len(U), 'largest', [len(u) for u in U[:8]]); st = {'pool': show('pool', al)}
def masked(w):
    m = np.zeros((1024, 1024), bool)
    for s in w['mask']: m[slice(None, 128) if 'N' in s else slice(-128, None) if 'S' in s else slice(None), slice(None, 128) if 'W' in s else slice(-128, None) if 'E' in s else slice(None)] = True
    return m.mean()
if a.fresh: fr = [w for w in W if w['src'] == 'fresh']; print('128 px mask: fresh windows with a masked side', sum(bool(w['mask']) for w in fr), '| mean share of a fresh window masked', round(float(np.mean([masked(w) for w in fr])), 3), '(letter counts below are before the mask)')
name = lambda ix: sorted(W[i]['win'] for i in ix); (f0, f1), _ = split(al, 0, forge=True); dr = sorted(set(al) - set(f0) - set(f1)); st['dropped'] = show('dropped, fold border', dr) if dr else None; J = dict(dropped=name(dr), folds={})
for f, ix in enumerate((f0, f1)):
    st[f'fold {f}'] = show(f'fold {f}', ix); (h0, h1), _ = split(list(ix), 10 + f); (tn, inn), _ = split(list(ix), 20 + f, .12); st[f'fold {f} halves'] = [show(f'  half {f}{"ab"[k]}', h) for k, h in enumerate((h0, h1))]; print(f'    dropped from the halves only: {len(ix) - len(h0) - len(h1)}'); st[f'fold {f} inner'] = show(f'  inner {f} (w only)', inn); st[f'fold {f} train'] = show(f'  train {f} (cgen)', tn); print(f'    in the fold but in neither train nor inner: {len(ix) - len(tn) - len(inn)}')
    for c, u in enumerate(units(list(ix), False, .01)):
        for i in u: W[i]['comp'] = f'f{f}c{c}'
    J['folds'][f] = dict(windows=name(ix), train=name(tn), inner=name(inn), half_a=name(h0), half_b=name(h1))
lk = leak(np.r_[f0, f1], np.r_[np.zeros(len(f0)), np.ones(len(f1))]); print('largest share of any window in the other fold', round(float(lk.max()), 4)); J['inner_rule'] = 'windows in fold f inner: never trained on; only choose w for model f and feed its training log. The windows of BOTH inner sets are excluded from every deciding item and every ink-strength ratio'; J.update(status='DRAFT, not frozen', rule=__doc__, code_md5=m5(os.path.abspath(__file__)), inputs={os.path.basename(p): v for p, v in got.items()}, supply_md5=m5(f'{S}/data/V5_SUPPLY.json'), bank_index_md5=m5(bank), fresh=a.fresh and dict(file=os.path.basename(a.fresh), md5=m5(a.fresh)), threshold=a.thr, draws=a.draws, seed=SEED, max_cross_share=float(lk.max()), report=out, stats=st, units=[name(u) for u in U], window_info={w['win']: {k: w[k] for k in ('sample', 'seg', 'y0', 'x0', 'src', 'unit', 'mask', 'comp') if k in w} | dict(letters=dict(zip(BINS, w['n']))) for w in W})
json.dump(J, open(a.out, 'w'), indent=1); print(a.out, m5(a.out))

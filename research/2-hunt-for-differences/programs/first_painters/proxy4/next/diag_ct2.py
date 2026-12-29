"""
FOUR crops per painted letter, same outline K: REAL (own place) | USED (painted, as a reader gets it: LAWS' depth shift and strength) | RAW (the same painted letter with shift 0 and factor 1: the painter without our dials) | BLANK (USED's and RAW's papyrus before painting).
Old numbers (diag_ct.py 4d307b2d, imported): USED and RAW side by side, so a fault of the dials can be told from a fault of the painter.
NEIGHBOURS LEFT OUT: px closer than 20 px to any other labelled ink of the REAL place (or of the host spot) are used in no crop of that letter outside K; diag_ct.py's edge bins beyond 4 px did not do this.
NEW, inside K at the ink's depth (m = depth-weighted map):
 patches        log variance inside K of m smoothed over 4 px within K: strong and weak stretches of one stroke | spots: (p95 - p50) - (p50 - p5) of m smoothed 1 px: drops and blobs | gaps: m in the darkest fifth of the deep layers inside K minus m elsewhere in K: does ink fill or skip cracks | fibres: log ratio of m's slope across / along the papyrus grain, grain = structure tensor of the deep layers | depth wobble: spread over four pieces of K of the ink's depth (slope of the depth pattern) | thickness in depth: the profile's share in the width pattern | deep layers under ink: deep map in K minus nearby blank
NEW, around K: halo 2-8 px along the grain minus across it | halo 2-8 px | halo 8-14 px (neighbours left out)
NEW, the papyrus itself, nearby blank, no ink: ground brightness, ground texture 1-2 / 4-8 px, ground streaks (slope across / along the grain), ground layers together. Here 'minus BLANK' is empty; painted - real is the line to read.
NEW, labels: share of ink px in the 128 px crop around the letter, real against painted.
Not measured: stroke width and letter shape; painted letters carry real outlines, so they can't differ.
REPEATS = the 95 % range of painted - real leaves out 0 with the same sign in BOTH painters and BOTH scrolls; only such lines go on the difference list. Single flags are expected by chance.
"""
import argparse, json, os, sys, time; H = os.path.dirname(os.path.abspath(__file__)); P4 = os.path.dirname(H) if os.path.exists(f'{os.path.dirname(H)}/main4so.py') else H; sys.path[:0] = [H, P4]; import cv2, numpy as np, diag_ct as Q1; from scipy import ndimage as ndi
KINDS = ('REAL', 'USED', 'RAW', 'BLANK'); blur1 = lambda a, s: cv2.GaussianBlur(a, (0, 0), s, borderType=cv2.BORDER_REFLECT)
NEW = ['patches', 'spots', 'gaps', 'fibres', 'depth wobble', 'thickness in depth', 'deep layers under ink', 'halo along - across the grain', 'halo 2-8 px', 'halo 8-14 px']; GROUND = ['ground brightness', 'ground texture 1-2 px', 'ground texture 4-8 px', 'ground streaks', 'ground layers together']; LAB = ['ink px in the crop']
def grain(f):
    """unit vector ALONG the grain of a map: the direction in which it changes least"""
    g = blur1(f, 1.5); y, x = np.gradient(g); J = np.array([[(y * y).mean(), (x * y).mean()], [(x * y).mean(), (x * x).mean()]]); return np.linalg.eigh(J)[1][:, 0]
def slopes(m, u, M): y, x = np.gradient(blur1(m, 1)); a, c = (u[0] * y + u[1] * x)[M], (-u[1] * y + u[0] * x)[M]; return float(np.log((c ** 2).mean() / (a ** 2).mean()))
def pieces(K):
    """K cut into four pieces of equal size along its long axis"""
    y, x = np.nonzero(K); p = np.stack([y, x], 1) - [y.mean(), x.mean()]; t = p @ np.linalg.eigh(p.T @ p)[1][:, 1]; o = np.full(K.shape, -1); o[y, x] = np.minimum(np.argsort(np.argsort(t)) * 4 // len(t), 3); return [o == i for i in range(4)]
def patterns(ink): a = np.asarray(ink, float); u = lambda v: v / np.sqrt((v ** 2).sum()); return u(np.gradient(a)), u(np.gradient(np.gradient(a)))
def more(X, K, N, sd, near, q, pat, free):
    """X (17,h,w) normalised; K outline; N nearby blank; near = per px, vector from the nearest px of K; free = px without any other ink within 20 px"""
    w, far = q; m = np.tensordot(w, X, 1).astype(np.float32); f = np.tensordot(far, X, 1).astype(np.float32); u = grain(f); kf = K.astype(np.float32); base = m[N].mean(); o = {}
    z = blur1(m * kf, 4) / np.maximum(blur1(kf, 4), 1e-3); o['patches'] = float(np.log(z[K].var())); p = np.percentile(blur1(m, 1)[K], [5, 50, 95]); o['spots'] = float((p[2] - p[1]) - (p[1] - p[0])); g = blur1(f, 1); d = g <= np.percentile(g[K], 20); o['gaps'] = float(m[K & d].mean() - m[K & ~d].mean()); o['fibres'] = slopes(m, u, K)
    pr = [X[:, c].mean(1) - X[:, N].mean(1) for c in pieces(K)]; o['depth wobble'] = float(np.std([pat[0] @ a for a in pr])); o['thickness in depth'] = float(pat[1] @ (X[:, K].mean(1) - X[:, N].mean(1))); o['deep layers under ink'] = float(f[K].mean() - f[N].mean())
    r = free & (sd > 2) & (sd <= 8); c = np.abs(near[0] * u[0] + near[1] * u[1]) / np.maximum(np.hypot(*near), 1e-6); al, ac = r & (c > .8), r & (c < .6); o['halo along - across the grain'] = float(m[al].mean() - m[ac].mean()) if min(al.sum(), ac.sum()) > 40 else np.nan; far_ = free & (sd > 8) & (sd <= 14); o['halo 2-8 px'] = float(m[r].mean() - base) if r.sum() > 40 else np.nan; o['halo 8-14 px'] = float(m[far_].mean() - base) if far_.sum() > 40 else np.nan
    n = X[:, N]; o['ground brightness'] = float(base); e = [blur1(m, s) for s in (1, 2, 4, 8)]; o['ground texture 1-2 px'] = float(np.log((e[0] - e[1])[N].var())); o['ground texture 4-8 px'] = float(np.log((e[2] - e[3])[N].var())); o['ground streaks'] = slopes(m, u, N); C = np.corrcoef(n); o['ground layers together'] = float(np.diag(C, 1).mean()); return o
def fill(a, w):
    """missing numbers (too few px) get weight 0: -> values, letters kept"""
    ok = np.isfinite(a); return np.where(ok, a, 0.), ok
def lines(T, names, b, g, kinds):
    """every new number: each painted kind against REAL"""
    O = {}
    for n in names:
        v = {k: np.array([x[n] for x in T[k]], float) for k in kinds}; ok = np.all([np.isfinite(a) for a in v.values()], 0); u, h = np.unique(g[ok], return_inverse=True); c = b[ok]
        if len(u) < 6 or set(c) != {0, 1, 2}: O[n] = None; continue
        W = Q1.weights(c, h, len(u)); O[n] = {k: Q1.compare(v['REAL'][ok], v[k][ok], v['BLANK'][ok], W) for k in kinds if k in ('USED', 'RAW')}; O[n]['control'] = Q1.control(v['REAL'][ok], c, h, len(u)); O[n]['letters'] = int(ok.sum())
    return O
def analyse(T, b, g):
    b, g = np.asarray(b), np.asarray(g); return dict(letters=len(b), places=len(np.unique(g)), new=lines(T, NEW + GROUND + LAB, b, g, KINDS), old={k: Q1.analyse(dict(REAL=T['REAL'], PAINTED=T[k], BLANK=T['BLANK']), b, g) for k in ('USED', 'RAW')})
def flat(G):
    """one group -> {(line, kind): painted - real with range}"""
    o = {(n, k): x[k]['diff'] for n, x in G['new'].items() if x for k in ('USED', 'RAW')}
    for k in ('USED', 'RAW'): o |= {(n, k): x['diff'] for n, x in G['old'][k]['lines'].items()}
    return o
def spreads(G):
    o = {(n, k): x[k]['spread_diff'] for n, x in G['new'].items() if x and n not in GROUND + LAB for k in ('USED', 'RAW')}
    for k in ('USED', 'RAW'): o |= {(n, k): x['spread_diff'] for n, x in G['old'][k]['lines'].items()}
    return o
def repeats(O, f):
    gs = [O[n] for n in O if n != 'ALL']; fs = [f(G) for G in gs]; out = []
    for key in f(O['ALL']):
        v = [x.get(key) for x in fs]
        if len(v) == 4 and all(v) and (all(x[1] > 0 for x in v) or all(x[2] < 0 for x in v)): out.append(key)
    return out
def show(O):
    r = lambda d: f'{d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]'; rep, srep = set(repeats(O, flat)), set(repeats(O, spreads)); print('TUNING AND DIAGNOSIS ONLY, not a result. USED = painted with our dials (what readers get); RAW = the painter without them.')
    print('\nREPEATS in both painters and both scrolls, painted against real:'); [print(f'  {n} ({k})') for n, k in sorted(rep)]; print('REPEATS, spread between letters:'); [print(f'  {n} ({k})') for n, k in sorted(srep)]
    for nm, G in O.items():
        print(f"\n{nm}: {G['letters']} letters, {G['places']} places\n  {'':32s}{'real - blank':>26s}{'USED - blank':>26s}{'RAW - blank':>26s}{'USED - real':>26s}{'RAW - real':>26s}  spread real / USED / RAW, false alarms")
        rows = [(n, x['USED'], x['RAW'], x['control']) for n, x in G['new'].items() if x] + [(n, x, G['old']['RAW']['lines'][n], x['control_false_alarms']) for n, x in G['old']['USED']['lines'].items()]
        for n, u, w, c in rows: s = lambda d: ' *' if not d[1] <= 0 <= d[2] else '  '; print(f"  {n:32s}{r(u['real_effect']):>26s}{r(u['painted_effect']):>26s}{r(w['painted_effect']):>26s}{r(u['diff']) + s(u['diff']):>28s}{r(w['diff']) + s(w['diff']):>28s}  {u['spread_real'][0]:.3f} / {u['spread_painted'][0]:.3f} / {w['spread_painted'][0]:.3f}, {c:.0%}")
        for k in ('USED', 'RAW'): d = G['old'][k]['depth']; print(f"  depth, {k}: move painted by {d['layers_to_move_painted']} layers; correlation {r(d['correlation'])}; spread painted / real {r(d['spread_between_letters_painted_over_real'])}; profile {d['painted']}")
        print('  depth, real:', G['old']['USED']['depth']['real'])
def quads(pack, split, inkroot, c, limit=None):
    import a3data as A, items3, main4so as M; cg5, px, a2, run = A.frozen(); D = A.Data(pack, int(c[0])); ink = M.Ink(f'{inkroot}/ink_{c}', c, pack, D, A.md5f(split), False); P = items3.cg5.Pack(pack, int(c[0]), 'train'); z = np.load(f'{inkroot}/ink_{c}/UNIT.npz'); q, pat = Q1.lean(z['ink']), patterns(z['ink']); r0 = np.random.default_rng([56, A.CELLS.index(c)]); first = {}
    for i in r0.permutation(len(ink.I)): first.setdefault(int(ink.I[i, 2]), int(i))
    T, b, g, sc, skip = {k: [] for k in KINDS}, [], [], [], dict(no_paint=0, small=0)
    for j in sorted(first)[:limit]:
        i = first[j]; r = ink.I[i]; s, h = P.names[r[3]], P.names[r[6]]; K, _, Tf = items3.outline(P, r); e = None
        for t in range(50):
            rg = np.random.default_rng([5600, i, t]); k0 = M.U.shift(rg, ink.L['depth'][f'{ink.m} {ink.sc[i]}']); _, _, k, f, _ = M.U.draw(ink.L, ink.m, ink.sc[i], ink.t[i], k0, int(rg.integers(2 ** 62)))
            if k is not None: e = f * M.mv(ink.D[i] / 128., k); break
        if e is None: skip['no_paint'] += 1; continue
        cut = lambda a, y, x: np.array(a[..., y:y + 160, x:x + 160]); V, Bx = cut(D.V(s), r[4], r[5]), cut(D.V(h), r[7], r[8]); al = cut(px.allow_of(D.T(s), D.P(s)), r[4], r[5]); ts, th = cut(D.T(s), r[4], r[5]), cut(D.T(h), r[7], r[8]); sd, N = Q1.region(K, al); _, Nh = Q1.region(K, ink.lab[i] == 0); away = lambda t: ndi.distance_transform_edt(~((t >= 64) & (sd > 6))) >= 20; free = away(ts) & away(th); N, Nh = N & free, Nh & free
        if min(N.sum(), Nh.sum()) < 200 or K.sum() < 100: skip['small'] += 1; continue
        ix = ndi.distance_transform_edt(~K, return_distances=False, return_indices=True); near = np.indices(K.shape) - ix; st = {n: px.norm_stats(D, [n])[0] for n in (s, h)}; nm = lambda a, n: ((a.astype(np.float32) - st[n][0]) / st[n][1]); C = dict(REAL=(nm(V, s), N), USED=(nm(ink.crop(Bx, i, e), h), Nh), RAW=(nm(ink.crop(Bx, i, ink.D[i] / 128.), h), Nh), BLANK=(nm(Bx, h), Nh)); mid = (slice(16, 144), slice(16, 144)); lr, lp = float((ts[mid] >= 128).mean()), float((ink.lab[i][mid] == 1).mean())
        for k, (X, n) in C.items(): T[k].append(Q1.measure(X, K, n, sd, q) | more(X, K, n, sd, near, q, pat, free) | {LAB[0]: lr if k == 'REAL' else lp if k != 'BLANK' else 0.})
        b.append(int(r[0])); g.append(D.seg[s]); sc.append(ink.sc[i])
    return T, b, g, sc, skip
def main():
    p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'ink', 'out')]; p.add_argument('--cells', default='0A,0B,1A,1B'); p.add_argument('--limit', type=int); a = p.parse_args(); import a3data as A; assert A.md5f(a.split) == '9a50c243ad3e181ed336c78768dbcb63', 'REFUSED: another split'; assert A.md5f(Q1.__file__).startswith('4d307b2d'), 'REFUSED: another diag_ct.py'; cv2.setNumThreads(2); T = {k: [] for k in KINDS}; b, g, sc, m = [], [], [], []; t0 = time.time()
    for c in a.cells.split(','): t, x, y, z, skip = quads(a.pack, a.split, a.ink, c, a.limit); [T[k].extend(t[k]) for k in T]; b += x; g += y; sc += z; m += [1 - int(c[0])] * len(x); print(f'{c}: {len(x)} letters, left out {skip}, {time.time() - t0:.0f} s', flush=True)
    b, g, sc, m = map(np.array, (b, g, sc, m)); pick = lambda ok: analyse({k: [v[i] for i in np.flatnonzero(ok)] for k, v in T.items()}, b[ok], g[ok]); O = {n: pick(ok) for n, ok in [('ALL', np.ones(len(b), bool))] + [(f'painter {q}', m == q) for q in (0, 1)] + [(s, sc == s) for s in sorted(set(sc))] if ok.sum() > 50 and len(set(g[ok])) > 5 and set(b[ok]) == {0, 1, 2}}; show(O); S = lambda f: [list(x) for x in repeats(O, f)]
    json.dump(dict(code=A.md5f(os.path.abspath(__file__)), cells=a.cells, limit=a.limit, repeats=S(flat), repeats_spread=S(spreads), groups=O), open(a.out + '.tmp', 'w'), indent=1); os.replace(a.out + '.tmp', a.out)
if __name__ == '__main__': main()

"""Fits dials.py to real ink and checks the result on OTHER places. Diagnosis and tuning, never a result. Public TRAIN, training halves of A only; V2, the 33 windows, A's scores, 0211 are not opened. CPU.
Places (surface components) are cut in two halves by a seeded draw, per scroll: FIT (dial values come only from here) and CHECK (only looked at with the finished version). Counted: every look at CHECK is logged in OUT/CHECK_LOOKS.txt.
 cache PACK SPLIT3 INKROOT DIR            one letter = real crop, bare host, outline, halo, saved delta, masks; nothing is measured
 fit DIR V.json [--n 900] [--procs 4]     moments of real ink minus bare papyrus on FIT -> dial values, one dial after the other, three rounds
 check DIR V.json OUT [--wide 1.5] [--procs 4]   diag_ct2.py's whole list on CHECK: REAL, USED = this version, RAW = the saved paint without dials, BLANK
A difference is CLOSED if RAW's range leaves out 0 and the version's doesn't; NEW if it's the other way round; OPEN if both leave it out."""
import argparse, json, os, sys, time; H = os.path.dirname(os.path.abspath(__file__)); P4 = os.path.dirname(H) if os.path.exists(f'{os.path.dirname(H)}/main4so.py') else H; sys.path[:0] = [H, P4]; import cv2, numpy as np, dials as L, diag_ct2 as Q; from multiprocessing import Pool; from scipy import ndimage as ndi
Q1 = Q.Q1; SC = ('PHerc0139', 'PHerc0814'); MIX = Q1.MIXW; _G = {}
def cache(pack, split, inkroot, out):
    import a3data as A, items3, main4so as M; assert A.md5f(split) == '9a50c243ad3e181ed336c78768dbcb63', 'REFUSED: another split'; cg5, px, a2, run = A.frozen(); os.makedirs(out, exist_ok=True); J = []
    for c in A.CELLS:
        D = A.Data(pack, int(c[0])); ink = M.Ink(f'{inkroot}/ink_{c}', c, pack, D, A.md5f(split), False); P = items3.cg5.Pack(pack, int(c[0]), 'train'); r0 = np.random.default_rng([56, A.CELLS.index(c)]); first = {}
        for i in r0.permutation(len(ink.I)): first.setdefault(int(ink.I[i, 2]), int(i))
        z = np.load(f'{inkroot}/ink_{c}/UNIT.npz'); np.save(f'{out}/unit.npy', z['ink'])
        for j in sorted(first):
            i = first[j]; r = ink.I[i]; s, h = P.names[r[3]], P.names[r[6]]; K, _, _ = items3.outline(P, r); cut = lambda a, y, x: np.array(a[..., y:y + 160, x:x + 160]); V, B = cut(D.V(s), r[4], r[5]), cut(D.V(h), r[7], r[8]); al = cut(px.allow_of(D.T(s), D.P(s)), r[4], r[5]); ts, th = cut(D.T(s), r[4], r[5]), cut(D.T(h), r[7], r[8]); sd, N = Q1.region(K, al); _, Nh = Q1.region(K, ink.lab[i] == 0); away = lambda t: ndi.distance_transform_edt(~((t >= 64) & (sd > 6))) >= 20; free = away(ts) & away(th); N, Nh = N & free, Nh & free
            if min(N.sum(), Nh.sum()) < 200 or K.sum() < 100: continue
            st = [tuple(float(v) for v in px.norm_stats(D, [n])[0]) for n in (s, h)]; mid = (slice(16, 144), slice(16, 144)); f = f'{out}/{c}_{j:05d}.npz'; np.savez(f, V=V, B=B, K=K, M=np.unpackbits(ink.M[i]).reshape(160, 160).astype(bool), N=N, Nh=Nh, free=free, D=ink.D[i], st=np.array(st), lr=float((ts[mid] >= 128).mean()), lp=float((ink.lab[i][mid] == 1).mean())); J.append(dict(f=os.path.basename(f), cls=int(r[0]), place=D.seg[s], sc=ink.sc[i], m=1 - int(c[0]), id=len(J)))
        print(c, len(J), 'letters', flush=True)
    json.dump(dict(letters=J, ink={c: A.md5f(f'{inkroot}/ink_{c}/INK.json') for c in A.CELLS}, code=A.md5f(os.path.abspath(__file__))), open(f'{out}/LETTERS.json', 'w'))
def halves(J):
    r = np.random.default_rng(1512); o = {}
    for s in SC: p = sorted({x['place'] for x in J if x['sc'] == s}); o |= {q: k % 2 for k, q in enumerate(np.array(p)[r.permutation(len(p))].tolist())}
    return o                                                                     # place -> 0 FIT, 1 CHECK
def init(d): cv2.setNumThreads(1); u = np.load(f'{d}/unit.npy'); _G.update(d=d, q=Q1.lean(u), pat=Q.patterns(u))
def numbers(z, kind, V, wide, x, fast):
    """every number of diag_ct2 for one letter and one kind of crop"""
    q, pat = _G['q'], _G['pat']; K, M = z['K'], z['M']; st = z['st'][0 if kind == 'REAL' else 1]
    if kind == 'REAL': X = z['V']
    elif kind == 'BLANK': X = z['B']
    elif kind == 'RAW': X = L.crop(z['B'], M, z['D'] / 128.)
    else: d = L.draw(V, f"{x['m']} {x['sc']}", x['sc'], x['cls'], np.random.default_rng([1513, x['id']]), wide); X = L.crop(z['B'], M, L.ink(z['D'] / 128., M, K, z['B'], st[1], q[0], d))
    X = (X.astype(np.float32) - np.float32(st[0])) / np.float32(st[1]); N = z['N'] if kind == 'REAL' else z['Nh']; sd = cv2.distanceTransform((~K).astype(np.uint8), cv2.DIST_L2, 5) - cv2.distanceTransform(K.astype(np.uint8), cv2.DIST_L2, 5)
    near = np.indices(K.shape) - ndi.distance_transform_edt(~K, return_distances=False, return_indices=True); o = Q1.measure(X, K, N, sd, q) | Q.more(X, K, N, sd, near, q, pat, z['free']) | {Q.LAB[0]: {'REAL': float(z['lr']), 'BLANK': 0.}.get(kind, float(z['lp']))}; o['tilt'] = float(pat[0] @ o['profile']); return o
def one(a): x, kinds, V, wide = a; z = dict(np.load(f"{_G['d']}/{x['f']}")); return {k: numbers(z, k, V, wide, x, False) for k in kinds}
def weigh(J):
    c = np.array([x['cls'] for x in J]); n = np.bincount(c, minlength=3); w = np.where(n > 0, MIX, 0)[c] / n[c]; return w / w.sum()
def mom(v, w): v = np.asarray(v, float); ok = np.isfinite(v); w = w[ok] / w[ok].sum(); m = w @ v[ok]; return m, w @ (v[ok] - m) ** 2
def fit(d, out, n, procs):
    J = json.load(open(f'{d}/LETTERS.json')); J = J['letters']; h = halves(J); F = [x for x in J if h[x['place']] == 0]; r = np.random.default_rng(1514); grp = lambda x: f"{x['m']} {x['sc']}"; GS = sorted({grp(x) for x in F}); pick = []
    for g in GS:
        for c in range(3): q = [x for x in F if grp(x) == g and x['cls'] == c]; pick += [q[i] for i in r.permutation(len(q))[:max(int(n / len(GS) * MIX[c]), 12)]]
    F = pick; gi = {g: [i for i, x in enumerate(F) if grp(x) == g] for g in GS}; si = {s: [i for i, x in enumerate(F) if x['sc'] == s] for s in SC}; w = {k: weigh([F[i] for i in v]) for k, v in (gi | si).items()}; say = lambda *a: print(f'{time.strftime("%H:%M:%S")}', *a, flush=True); say(f'FIT: {len(F)} letters, {len({x["place"] for x in F})} places', {k: len(v) for k, v in gi.items()})
    with Pool(procs, init, (d,)) as P:
        run = lambda kinds, V=None: P.map(one, [(x, kinds, V, 1.) for x in F], chunksize=8); R = run(('REAL', 'BLANK', 'RAW')); get = lambda S, k, name, idx: np.array([S[i][k][name] for i in idx], float)
        def excess(S, k, name, ix, ws): a, b = mom(get(S, k, name, ix), ws), mom(get(R, 'BLANK', name, ix), ws); return a[0] - b[0], np.sqrt(max(a[1] - b[1], 0))
        real = {(s, nm): excess(R, 'REAL', nm, si[s], w[s]) for s in SC for nm in ('strength', 'tilt', 'patches', 'halo 2-8 px', 'texture ink depth 4-8 px', 'texture ink depth 2-4 px')}; prof = lambda S, k, ix, ws: ws @ (np.array([S[i][k]['profile'] for i in ix]) - np.array([R[i]['BLANK']['profile'] for i in ix])); unit = lambda p, q0: p / max(q0 @ p, 1e-3); q0 = Q1.lean(np.load(f'{d}/unit.npy'))[0]
        V = dict(on=[], floor=0., G={g: dict(c=0., a=0., lobe=[0.] * 17, h=0., hs=0., p=0., ps=0., b=0., bs=0.) for g in GS}, S={})
        for s in SC:
            for c in range(3): ix = [i for i in si[s] if F[i]['cls'] == c]; t = excess(R, 'REAL', 'strength', ix, np.full(len(ix), 1 / max(len(ix), 1))); V['S'][f'{s} {c}'] = dict(t=float(t[0]), ts=float(t[1]), letters=len(ix))
        V['floor'] = float(.2 * np.mean([real[s, 'strength'][0] for s in SC])); say('real strength by scroll and class', {k: (round(v['t'], 3), round(v['ts'], 3), v['letters']) for k, v in V['S'].items()})
        def deeper(a, b):
            """layers by which profile b has to move to fit a best, refined to a fraction"""
            e = np.array([np.dot(L.mv(b, k), a) / max(np.linalg.norm(L.mv(b, k)), 1e-9) for k in range(-6, 7)]); i = int(e.argmax()); f = 0.
            if 0 < i < 12: q = e[i - 1] - 2 * e[i] + e[i + 1]; f = .5 * (e[i - 1] - e[i + 1]) / q if q < 0 else 0.
            return float(i - 6 + f)
        for g in GS: s = g.split(' ')[1]; V['G'][g]['c'] = deeper(prof(R, 'REAL', si[s], w[s]), prof(R, 'RAW', gi[g], w[g]))
        V['on'] = ['depth', 'strength']
        def solve(name, stat, grid, by='mean', pair=None):
            """dial <- value on a grid whose statistic meets real's, per group, linear between grid points, never beyond its ends"""
            res = {g: [] for g in GS}
            for v in grid:
                for g in GS: V['G'][g][name] = float(v)
                S = run(('USED',), V)
                for g in GS: res[g].append(excess(S, 'USED', stat, gi[g], w[g])[0 if by == 'mean' else 1])
            for g in GS: y = np.array(res[g]); t = real[g.split(' ')[1], stat][0 if by == 'mean' else 1]; o = np.argsort(y); V['G'][g][name] = float(np.interp(t, y[o], np.array(grid, float)[o])); say(f'   {g}: {name} = {V["G"][g][name]:+.2f}   (real {t:+.3f}; on the grid {y.round(3).tolist()})')
        for k in (1, 2, 3):
            say(f'round {k}'); V['on'] = [x for x in V['on'] if x != 'lobe']; S = run(('USED',), V)
            for g in GS: s = g.split(' ')[1]; V['G'][g]['c'] = float(np.clip(V['G'][g]['c'] + deeper(prof(R, 'REAL', si[s], w[s]), prof(S, 'USED', gi[g], w[g])), -6, 6))
            say('depth', {g: round(V['G'][g]['c'], 2) for g in GS}); S = run(('USED',), V)        # strength is measured at one fixed depth, so letters drawn deeper are scaled up more and pull the mean: the centre is set again once the other dials are on
            for g in GS: s = g.split(' ')[1]; V['G'][g]['lobe'] = (unit(prof(R, 'REAL', si[s], w[s]), q0) - unit(prof(S, 'USED', gi[g], w[g]), q0)).round(4).tolist()
            V['on'] = sorted(set(V['on']) | {'lobe'}); solve('a', 'tilt', (0, 1, 2, 3.5), 'spread'); V['on'] = sorted(set(V['on']) | {'halo'}); solve('h', 'halo 2-8 px', (0, .33, .66, 1.)); V['on'] = sorted(set(V['on']) | {'patch'}); solve('p', 'patches', (0, .35, .7, 1.1)); V['on'] = sorted(set(V['on']) | {'smooth'}); solve('b', 'texture ink depth 4-8 px', (-.3, 0, .3, .6)); solve('bs', 'texture ink depth 4-8 px', (0, .25, .5), 'spread')
            for g in GS: V['G'][g]['hs'], V['G'][g]['ps'] = .3 * V['G'][g]['h'], .3 * V['G'][g]['p']
    V['made'] = dict(letters=len(F), ids=sorted(x['id'] for x in F), code=[Q1.__name__, time.strftime('%F %T')]); json.dump(V, open(out + '.tmp', 'w'), indent=1); os.replace(out + '.tmp', out); say('written', out)
def check(d, vf, out, wide, procs):
    V = json.load(open(vf)); J = json.load(open(f'{d}/LETTERS.json'))['letters']; h = halves(J); C = [x for x in J if h[x['place']] == 1]; assert not {x['id'] for x in C} & set(V['made']['ids']), 'REFUSED: a fitted letter among the checked ones'; open(f'{os.path.dirname(out) or "."}/CHECK_LOOKS.txt', 'a').write(f"{time.strftime('%F %T')} {os.path.basename(vf)} wide {wide}\n")
    with Pool(procs, init, (d,)) as P: S = P.map(one, [(x, Q.KINDS, V, wide) for x in C], chunksize=8)
    T = {k: [s[k] for s in S] for k in Q.KINDS}; b, g, sc, m = (np.array([x[k] for x in C]) for k in ('cls', 'place', 'sc', 'm')); pick = lambda ok: Q.analyse({k: [v[i] for i in np.flatnonzero(ok)] for k, v in T.items()}, b[ok], g[ok]); O = {n: pick(ok) for n, ok in [('ALL', np.ones(len(b), bool))] + [(f'painter {q}', m == q) for q in (0, 1)] + [(s, sc == s) for s in SC]}; summary(O); Q.show(O); json.dump(O, open(out, 'w'))
def summary(O):
    print('CHECK places, never used for fitting. CLOSED / OPEN / NEW, paint without dials -> this version (ALL; range of painted - real).')
    for what, f in (('mean', Q.flat), ('spread between letters', Q.spreads)):
        A = f(O['ALL'])
        for n in sorted({k[0] for k in A}):
            r, u = A[n, 'RAW'], A[n, 'USED']; a, c = (not x[1] <= 0 <= x[2] for x in (r, u))
            if a or c: print(f"  {'CLOSED' if a and not c else 'OPEN' if a else 'NEW'}  {what}: {n}: {r[0]:+.3f} [{r[1]:+.3f}, {r[2]:+.3f}] -> {u[0]:+.3f} [{u[1]:+.3f}, {u[2]:+.3f}]")
if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('cmd', choices=['cache', 'fit', 'check']); p.add_argument('a', nargs='+'); p.add_argument('--n', type=int, default=900); p.add_argument('--procs', type=int, default=4); p.add_argument('--wide', type=float, default=1.); a = p.parse_args()
    if a.cmd == 'cache': cache(*a.a)
    elif a.cmd == 'fit': fit(*a.a, a.n, a.procs)
    else: check(*a.a, a.wide, a.procs)

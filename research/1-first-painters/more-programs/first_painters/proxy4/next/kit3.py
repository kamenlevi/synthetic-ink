"""
PLACES (surface components), per scroll: fit_dials.py's FIT half is cut again into TUNE and DEV. While building, a fix sees TUNE only. THE JUDGE IS CROSSED: fit() runs on TUNE and is judged on DEV, then the other way round, so all FIT places are judged by numbers taken from other places; at most 3 looks a fix, logged. The same fit() on both halves together gives the final parameters. fit_dials.py's CHECK half is for the merged painter v3 only: ONE look, the second in all (V2 had the first).
A FIX = file v3_<name>.py with: NAME; ORDER (int, place in the chain); TARGET (names of lines, 'mean: <line>' or 'spread: <line>'); OFF (parameters that change nothing); TRUTH (parameters for made-up letters); apply(E, K, M, B, st, w, p, r, x) -> E; fit(ctx) -> p.
 E (17,160,160) grey values that will be added, after painter v2's dials; K outline, M painted halo, B bare papyrus (uint8) under it; st = (middle, spread) of its window; w depth weights (unit length); r the fix's own random stream; x = dict(m painter, sc scroll, cls class, id). apply never sees the real crop.
 After each fix the ink is scaled back to the strength it had before that fix, unless the fix declares STRENGTH = True: such a fix is about strength itself, and 'mean: strength' then guards it like any other line. Nothing is added outside M.
ctx: ctx.J letters | ctx.real, ctx.blank, ctx.base: the numbers of every letter (base = painter v2) | ctx.run(p) numbers with this fix at p | ctx.raw(x) arrays of one letter, the real crop too | ctx.excess(S, line) -> per scroll (mean, spread) of S beyond bare papyrus, places and classes weighted | ctx.n fewer letters for speed
 kit3.py base DIR                        numbers of REAL, BLANK and painter v2 for TUNE and DEV, once
 kit3.py test v3_x.py DIR_TMP            made-up letters: OFF changes nothing, same stream same ink, fit() finds a made-up truth on unseen places
 kit3.py fit v3_x.py DIR P.json          fit() on TUNE
 kit3.py judge v3_x.py DIR P.json [--critic]   crossed: before (painter v2) -> after; writes P.json = fit() on both halves
 kit3.py final DIR OUT.json v3_x.py=P.json ...   the merged painter on CHECK, one look
kit3.py merged DIR v3_x.py v3_y.py ...  all fixes together, crossed on FIT, before CHECK is spent
RULES, version 2 (the checker, 16 Dec 21:12, a to g). Each line = painted - real with a 95 % range; CHANGE = after - before on the same letters and the same resamples. 99.9 % range = 1.68 x as wide as the 95 % range.
 TARGET MET: open before (range leaves out 0), distance to real at least halved, and the change's 95 % range leaves out 0. Not open before, or a line that neither painter v2's ink nor the fix moves beyond chance: CAN'T BE JUDGED HERE, never a pass. 'Closed' is only printed.
 NEW (blocks): not open before, its 99.9 % range leaves out 0 after, and moved by more than half the range's half-width. WORSE (blocks): open before, farther from real after, and the change's 99.9 % range leaves out 0. 'watch' lines are printed and don't decide.
 PASS = all targets met, no NEW, no WORSE. Looks are counted per target line, at most 3 each, whatever the fix is called. The DEV half is printed alone too (modules are built while seeing TUNE).
 EVERY LINE ALSO SHOWS BARE PAPYRUS - real: where that equals painted - real, the ink doesn't move the line, and a difference there can be papyrus alone. A target of that kind needs a papyrus control before its fix is used."""
import argparse, importlib.util, json, os, pickle, sys, time; H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, os.path.dirname(H)]; import cv2, numpy as np, dials2 as D2, fit_dials as F; from multiprocessing import Pool; from dials import crop; from scipy import ndimage as ndi
Q, Q1 = F.Q, F.Q1; V2F = f'{H}/../../../data/teach/dials/V2.json'; V2MD = '389b632c04c7b681a8009713cf0ca376'; _G = {}; LOOKS = 3; md5 = lambda f: __import__('hashlib').md5(open(f, 'rb').read()).hexdigest(); LAYOUT = Q.LAB[0]
def mod(f): s = importlib.util.spec_from_file_location(os.path.basename(f)[:-3], f); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
def parts(J):
    h = F.halves(J); r = np.random.default_rng(1717); o = {}
    for s in F.SC: p = sorted({x['place'] for x in J if x['sc'] == s and h[x['place']] == 0}); o |= {p[j]: ('TUNE', 'DEV')[i % 2] for i, j in enumerate(r.permutation(len(p)))}
    return {x['place']: o.get(x['place'], 'CHECK') for x in J}
def init(d, files): cv2.setNumThreads(1); _G.update(d=d, q=Q1.lean(np.load(f'{d}/unit.npy')), pat=Q.patterns(np.load(f'{d}/unit.npy')), V=json.load(open(V2F if not os.path.exists(f'{d}/V2.json') else f'{d}/V2.json')), L=[mod(f) for f in files])
def paint(z, x, P):
    """grey values added to the bare papyrus: painter v2, then the fixes in their order, then v2's strength again"""
    K, M, B, st, w = z['K'], z['M'], z['B'], z['st'][1], _G['q'][0]; d = D2.draw(_G['V'], f"{x['m']} {x['sc']}", x['sc'], x['cls'], np.random.default_rng([1513, x['id']])); E = np.zeros(B.shape, np.float32); E[:, M] = D2.ink(z['D'] / 128., M, K, B, st[1], w, d)
    if not P: return E
    s = lambda E: float(w @ E[:, K].mean(1))
    for m, p in sorted(zip(_G['L'], P), key=lambda a: a[0].ORDER):
        t = s(E); E = np.asarray(m.apply(E, K, M, B, (float(st[0]), float(st[1])), w, p, np.random.default_rng([1717, m.ORDER, x['id']]), {k: x[k] for k in ('m', 'sc', 'cls', 'id')}), np.float32); assert E.shape == B.shape and np.isfinite(E).all(), m.NAME
        E[:, ~M] = 0
        if t > 0 and not getattr(m, 'STRENGTH', False): E = E * np.float32(np.clip(t / max(s(E), 1e-2 * st[1]), 0, 12))
    return E
def nums(X, z, real):
    q, pat = _G['q'], _G['pat']; K = z['K']; st = z['st'][0 if real else 1]; X = (X.astype(np.float32) - np.float32(st[0])) / np.float32(st[1]); N = z['N'] if real else z['Nh']; sd = cv2.distanceTransform((~K).astype(np.uint8), cv2.DIST_L2, 5) - cv2.distanceTransform(K.astype(np.uint8), cv2.DIST_L2, 5); near = np.indices(K.shape) - ndi.distance_transform_edt(~K, return_distances=False, return_indices=True); return Q1.measure(X, K, N, sd, q) | Q.more(X, K, N, sd, near, q, pat, z['free']) | {LAYOUT: float(z['lr'] if real else z['lp'])}
def one(a):
    x, kind, P = a; z = dict(np.load(f"{_G['d']}/{x['f']}"))
    return nums(z['V'], z, True) if kind == 'REAL' else nums(z['B'], z, False) if kind == 'BLANK' else nums(crop(z['B'], z['M'], paint(z, x, P)[:, z['M']]), z, False)
def many(d, J, kind, files=(), P=(), procs=4):
    with Pool(procs, init, (d, list(files))) as p: return p.map(one, [(x, kind, list(P)) for x in J], chunksize=8)
def base(d, procs=4, names=('TUNE', 'DEV')):
    J = json.load(open(f'{d}/LETTERS.json'))['letters']; W = parts(J)
    for n in names:
        f = f'{d}/KIT3_{n}.pkl'
        if not os.path.exists(f): L = [x for x in J if W[x['place']] == n]; pickle.dump(dict(J=L, V2=V2MD, **{k: many(d, L, k, procs=procs) for k in ('REAL', 'BLANK', 'BASE')}), open(f + '.tmp', 'wb')); os.replace(f + '.tmp', f); print(n, len(L), 'letters', len({x['place'] for x in L}), 'places', flush=True)
def load(d, part):
    if part != 'FIT': return pickle.load(open(f'{d}/KIT3_{part}.pkl', 'rb'))
    a, b = load(d, 'TUNE'), load(d, 'DEV'); return {k: a[k] + b[k] for k in ('J', 'REAL', 'BLANK', 'BASE')} | dict(cut=len(a['J']))
class Ctx:
    def __init__(s, d, f, n=None, procs=4, part='TUNE'): T = load(d, part); i = np.sort(np.random.default_rng(1718).permutation(len(T['J']))[:n or len(T['J'])]); pick = lambda a: [a[k] for k in i]; s.d, s.f, s.procs, s.J, s.real, s.blank, s.base = d, f, procs, pick(T['J']), pick(T['REAL']), pick(T['BLANK']), pick(T['BASE']); s.w = Q1.lean(np.load(f'{d}/unit.npy'))[0]; s.say = lambda *a: print(time.strftime('%H:%M:%S'), *a, flush=True)
    def run(s, p): return many(s.d, s.J, 'FIX', [s.f], [p], s.procs)
    def raw(s, x): assert any(x['id'] == y['id'] for y in s.J), 'REFUSED: not a letter of this part'; return dict(np.load(f"{s.d}/{x['f']}"))
    def excess(s, S, line):
        o = {}
        for sc in F.SC:
            i = [k for k, x in enumerate(s.J) if x['sc'] == sc]
            if i: w = F.weigh([s.J[k] for k in i]); a, b = (F.mom([T[k][line] for k in i], w) for T in (S, s.blank)); o[sc] = (a[0] - b[0], float(np.sqrt(max(a[1] - b[1], 0))))
        return o
def lines(J, R, B, before, after):
    """{'mean: x' / 'spread: x': (before, after, change, bare)}: painted - real with its 95 % range; change = after - before, paired; bare = bare papyrus - real; last = painter v2 - bare papyrus, paired: does ink move this line at all?"""
    c, g = (np.array([x[k] for x in J]) for k in ('cls', 'place')); o = {}; v2 = lambda W, a: W @ a ** 2 - (W @ a) ** 2
    for k in [k for k in R[0] if np.ndim(R[0][k]) == 0 and k != LAYOUT]:
        a = np.array([[x[k] for x in T] for T in (R, B, before, after)], float); ok = np.isfinite(a).all(0); u, h = np.unique(g[ok], return_inverse=True)
        if len(u) < 6 or set(c[ok]) != {0, 1, 2}: continue
        W = Q1.weights(c[ok], h, len(u)); re, ba, be, af = a[:, ok]; q = Q1.rng95; m = lambda x: W @ x; o[f'mean: {k}'] = tuple(q(x) for x in (m(be - re), m(af - re), m(af - be), m(ba - re), m(be - ba)))
        if k not in Q.GROUND: s = [v2(W, x) for x in (re, ba, be, af)]; sd = [np.sqrt(np.maximum(x - s[1], 0)) for x in s]; o[f'spread: {k}'] = tuple(q(x) for x in (sd[2] - sd[0], sd[3] - sd[0], sd[3] - sd[2], sd[1] - sd[0], sd[2] - sd[1]))
    return o
def verdict(L, target, say=print):
    z = lambda r, f=1.: abs(r[0] - 0) <= 0 or r[0] - f * (r[0] - r[1]) <= 0 <= r[0] + f * (r[2] - r[0]); f = lambda r: f'{r[0]:+.3f} [{r[1]:+.3f}, {r[2]:+.3f}]'; met, can = [], []; bad = []
    for t in target: a, b, c, o, i = L[t]; can.append(not z(a) and (not z(i) or not z(c))); met.append(can[-1] and abs(b[0]) <= .5 * abs(a[0]) and not z(c)); say(f"  TARGET {t}: {f(a)} -> {f(b)} | change {f(c)} | bare {f(o)}  {'MET' if met[-1] else 'NOT MET' if can[-1] else 'CAN NOT BE JUDGED HERE: ' + ('not open before' if z(a) else 'no ink moves this line')}{', closed' if met[-1] and z(b) else ''}")
    for k, (a, b, c, o, i) in L.items():
        if k in target: continue
        h = (b[2] - b[1]) / 2; tag = None
        if z(a): tag = 'NEW' if not z(b, 1.68) and abs(b[0] - a[0]) > .5 * h else 'watch' if not z(b) else None
        else: tag = 'WORSE' if abs(b[0]) > abs(a[0]) and not z(c, 1.68) else 'open before'
        if tag: say(f'  {tag} {k}: {f(a)} -> {f(b)} | change {f(c)} | bare {f(o)}')
        bad += [k] * (tag in ('NEW', 'WORSE'))
    ok = all(met) and not bad; say(f"VERDICT: {'PASS' if ok else 'CAN NOT BE JUDGED HERE' if not all(can) else 'NO PASS'} (targets met {sum(met)} of {len(met)}, NEW or WORSE {len(bad)})"); return ok
def critic(d, J, files, P, views=('depth', 'layers', 'inside'), procs=3):
    """critic.py's classifiers, three folds by place; before and after. P = {part of the judged letter: parameters}"""
    with Pool(procs) as p: return p.map(cjob, [(d, J, list(files), P, v, k) for v in views for k in ('before', 'after')], chunksize=1)
def cjob(a):
    import critic as C, torch; torch.set_num_threads(2); d, J, files, P, v, kind = a; init(d, files); W = parts(json.load(open(f'{d}/LETTERS.json'))['letters']); hosts = {int(k): q[0] for k, q in json.load(open(f'{d}/HOSTS.json')).items()}; A, B = [], []
    for x in J: z = dict(np.load(f"{d}/{x['f']}")); K, M, st = z['K'], z['M'], z['st']; sd = cv2.distanceTransform((~K).astype(np.uint8), cv2.DIST_L2, 5) - cv2.distanceTransform(K.astype(np.uint8), cv2.DIST_L2, 5); n = lambda X, t: np.clip((X.astype(np.float32) - np.float32(t[0])) / np.float32(t[1]), -8, 8); A.append(C.view(v, n(z['V'], st[0]), K, M, z['N'], z['free'], sd)); B.append(C.view(v, n(crop(z['B'], M, paint(z, x, P[W[x['place']]] if kind == 'after' else [])[:, M]), st[1]), K, M, z['Nh'], z['free'], sd))
    A, B = np.stack(A), np.stack(B); Fo = C.folds(J); a_, b_ = np.zeros(len(J)), np.zeros(len(J))
    for f in range(C.FOLDS): te = np.flatnonzero(Fo == f); tr = C.clean(J, hosts, te); a_[te], b_[te] = C.logistic(A, B, tr, te) if v in C.NUM else C.cnn(A, B, tr, te, 100 * f + C.VIEWS.index(v), 12)
    return v, kind, C.rng((a_ > b_) + .5 * (a_ == b_), J)
def crossed(d, fs, procs):
    T = load(d, 'FIT'); A = []; P = {}
    for fitted, judged in (('DEV', 'TUNE'), ('TUNE', 'DEV')): P[judged] = [mod(f).fit(Ctx(d, f, procs=procs, part=fitted)) for f in fs]; A += many(d, load(d, judged)['J'], 'FIX', fs, P[judged], procs)          # in load('FIT')'s order
    return T, A, P
def shared(d):
    J = json.load(open(f'{d}/LETTERS.json'))['letters']; H = json.load(open(f'{d}/HOSTS.json')); W = parts(J); s = {}
    for x in J: s.setdefault(str(H[str(x['id'])]), set()).add(W[x['place']])
    return sum({'TUNE', 'DEV'} <= v for v in s.values())
def report(T, A, target):
    ok = verdict(lines(T['J'], T['REAL'], T['BLANK'], T['BASE'], A), target); W = [i for i in range(len(T['J'])) if i >= T['cut']]; g = lambda a: [a[i] for i in W]; L = lines(*map(g, (T['J'], T['REAL'], T['BLANK'], T['BASE'], A))); f = lambda r: f'{r[0]:+.3f} [{r[1]:+.3f}, {r[2]:+.3f}]'
    for t in target: print(f'  DEV half alone, report-only: {t}: {f(L[t][0])} -> {f(L[t][1])} | change {f(L[t][2])}')
    return ok
def judge(d, f, pf, crit, procs=4):
    m = mod(f); lg = f'{d}/KIT3_LOOKS.txt'; old = [l.split('|') for l in open(lg)] if os.path.exists(lg) else []; n = {t: sum(t in [q.strip() for q in l[2].split(';')] for l in old) for t in m.TARGET}; assert m.TARGET and max(n.values()) < LOOKS, f'REFUSED: looks used: {n}'; me = md5(os.path.abspath(__file__)); open(lg, 'a').write(f"{time.strftime('%F %T')} | {m.NAME} | {'; '.join(m.TARGET)} | fix {md5(f)} kit {me}\n"); T, A, P = crossed(d, [f], procs)
    print(f"{m.NAME}, looks before this one {n}, at most {LOOKS} a line. Crossed: {len(T['J'])} letters, {len({x['place'] for x in T['J']})} places, each judged by numbers from other places; {shared(d)} bare spots carry letters of both halves. Painted - real, painter v2 -> with the fix. Tuning ground, not a result."); ok = report(T, A, m.TARGET)
    if crit:
        for v, k, q in critic(d, T['J'], [f], P): print(f'  critic {v:7s} {k:6s} {q[0]:.3f} [{q[1]:.3f}, {q[2]:.3f}]  (.5 = can\'t tell; report-only)')
    p = m.fit(Ctx(d, f, procs=procs, part='FIT')); json.dump(p, open(pf, 'w'), indent=1); print('numbers from DEV', P['TUNE'][0], '| from TUNE', P['DEV'][0], '| both, written', p); print(f'fix {md5(f)} parameters {md5(pf)} kit {me}'); return ok
def merged(d, fs, procs=4): T, A, P = crossed(d, fs, procs); print(f"ALL FIXES TOGETHER, crossed on FIT, {len(T['J'])} letters. Tuning ground, not a result."); report(T, A, [t for f in fs for t in mod(f).TARGET]); print('kit', md5(os.path.abspath(__file__)), {f: md5(f) for f in fs})
def final(d, out, pairs, procs=4):
    fs, ps = zip(*[a.split('=') for a in pairs]); P = [json.load(open(p)) for p in ps]; assert not os.path.exists(out) and not os.path.exists(f'{d}/KIT3_FINAL_LOOK.txt'), 'REFUSED: CHECK was looked at for v3'; open(f'{d}/KIT3_FINAL_LOOK.txt', 'w').write(f"{time.strftime('%F %T')} {[(md5(f), md5(p)) for f, p in zip(fs, ps)]}\n"); base(d, procs, ('CHECK',)); T = load(d, 'CHECK'); print('PAINTER V3 ON CHECK, the second look at these places (V2 had the first). NOT A FRESH TEST: these places under V2 helped to choose which lines to work on. Tuning ground, not a result.'); L = lines(T['J'], T['REAL'], T['BLANK'], T['BASE'], many(d, T['J'], 'FIX', fs, P, procs)); verdict(L, [t for f in fs for t in mod(f).TARGET]); json.dump(L, open(out, 'w'), indent=1)
def test(f, tmp, procs=4):
    """made-up letters, no scroll voxel: 'real' = painter v2's ink with the fix at TRUTH on other papyrus"""
    m = mod(f); B1 = lambda a, s: cv2.GaussianBlur(a, (0, 0), s); u = np.exp(-.5 * ((np.arange(17) - 8) / 2.) ** 2); C = f'{tmp}/kit3_{m.NAME}_{os.getpid()}'; os.makedirs(C); np.save(f'{C}/unit.npy', u); V = json.load(open(V2F)); V['S'] = {s: dict(t=.6, ts=.15) for s in F.SC}; json.dump(V, open(f'{C}/V2.json', 'w')); init(C, [f]); J, H_ = [], {}
    def pap(r): g = sum(a * B1(r.standard_normal((160, 160)).astype(np.float32), s) for a, s in ((80, 3), (20, 1.5), (60, 6))); return np.stack([np.clip(120 + g * (.6 + .4 * np.cos(k / 3.)) + 6 * r.standard_normal((160, 160)) + 25 * B1(r.standard_normal((160, 160)).astype(np.float32), 2), 0, 255) for k in range(17)]).astype(np.uint8)
    for i in range(720):
        r = np.random.default_rng([4, i]); t = np.zeros((160, 160), np.uint8); cv2.line(t, (70 + int(r.integers(-9, 9)), 45), (80 + int(r.integers(-20, 20)), 115), 1, 13); K = t > 0; M = cv2.dilate(t, np.ones((25, 25), np.uint8)) > 0; A, B = pap(r), pap(r); x = dict(f=f'x_{i:05d}.npz', cls=int(r.choice(3, p=(.45, .35, .2))), place=f'p{i % 120}', sc=F.SC[i % 2], m=(i // 2) % 2, id=i); D = np.rint(10 * u[:, None] * B1(K.astype(np.float32), 1)[M][None] * 128).astype(np.int16); sd, N = Q1.region(K, np.ones(K.shape, bool)); z = dict(B=A, K=K, M=M, N=N, Nh=N, free=np.ones(K.shape, bool), D=D, st=np.array([[120., 24.]] * 2), lr=.1, lp=.1); V_ = crop(A, M, paint(z, x | dict(id=100000 + i), [m.TRUTH])[:, M]); np.savez(f'{C}/{x["f"]}', **(z | dict(B=B, V=V_))); J.append(x); H_[i] = [f'h{i % 120}']
        if i < 6: e = paint(z, x, []); a, b = (paint(z, x, [m.TRUTH]) for _ in '12'); assert np.allclose(paint(z, x, [m.OFF]), e, atol=1e-3), 'OFF changes the ink'; assert np.array_equal(a, b), 'the same stream gave other ink'; assert not np.allclose(a, e, atol=1e-2), 'TRUTH changes nothing'; assert not a[:, ~M].any()
    print('1 OFF changes nothing, same stream same ink, nothing outside the halo: True'); json.dump(dict(letters=J), open(f'{C}/LETTERS.json', 'w')); json.dump(H_, open(f'{C}/HOSTS.json', 'w')); base(C, procs); p = m.fit(Ctx(C, f, procs=procs)); json.dump(p, open(f'{C}/P.json', 'w')); print('2 fit ran; true', m.TRUTH, 'found', p); T = pickle.load(open(f'{C}/KIT3_DEV.pkl', 'rb')); print('3 made-up DEV places:'); ok = verdict(lines(T['J'], T['REAL'], T['BLANK'], T['BASE'], many(C, T['J'], 'FIX', [f], [p], procs)), m.TARGET); print('MADE-UP TEST', 'PASSED' if ok else 'NOT PASSED', 'fix', md5(f), 'kit', md5(os.path.abspath(__file__)))
if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('cmd', choices=['base', 'test', 'fit', 'judge', 'merged', 'final']); a.add_argument('a', nargs='+'); a.add_argument('--critic', action='store_true'); a.add_argument('--procs', type=int, default=4); a.add_argument('--n', type=int); a = a.parse_args(); assert md5(V2F) == V2MD, 'REFUSED: other painter v2'
    if a.cmd == 'base': base(a.a[0], a.procs)
    elif a.cmd == 'test': test(a.a[0], a.a[1], a.procs)
    elif a.cmd == 'fit': p = mod(a.a[0]).fit(Ctx(a.a[1], a.a[0], a.n, a.procs)); json.dump(p, open(a.a[2], 'w'), indent=1); print('written', a.a[2], md5(a.a[2]))
    elif a.cmd == 'judge': judge(a.a[1], a.a[0], a.a[2], a.critic, a.procs)
    elif a.cmd == 'merged': merged(a.a[0], a.a[1:], a.procs)
    else: final(a.a[0], a.a[1], a.a[2:], a.procs)

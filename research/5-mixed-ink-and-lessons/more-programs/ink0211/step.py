"""lab ink0211 step.py (the test page): which part of our 0211-like step (hostx.py) makes moved ink hard to read for a reader that never saw the step: the weaker texture (x .4, which weakens the ink itself as well, since a stroke is finer than the 24 px blur) or the depth (thinner sheet, nearer next sheet)? A learning check on the readers' own training letters, never a score, chooses no reader.
Pairs as the test page's REAL_H (moved ink on 0139 papyrus), batches 5000 to 5039 of start 511, each ink patch against TWO bare twins at the same place (the skeptic of the ranking test showed that one twin alone is luck to a good part). The same views in five dresses: REAL no step | TEX texture x .4 only | DEPTH sheet and next sheet only | ALL the step as trained | KEEP the step, but inside the outline (and 6 px round it) texture and ink keep full strength, in ALL views alike. In every dress the two bare twins against each other are the control.
step.py test | words (the words on made-up answers, opens nothing) | part I N (batches I::N of 40) | read (once; LOCK_STEP.txt: a verifier's LEARNING CHECK YES and PASS with this md5, and the judge's rule of 07:51:55)"""
import os, sys, json, time; os.environ['ARMS'] = 'REAL,REAL_H'; os.environ.pop('STREAM', None)
for v in ('OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ[v] = os.environ.get('STEP_THREADS', '1')
H = 'LABS/ink0211'; sys.path.insert(0, f'{H}/code'); import numpy as np, cv2, r0211d as D, r0211f as RF; B, Z, S, X, Q = D.B, D.Z, D.S, D.Z.X, D.Z.Q; ME = os.path.abspath(__file__)
assert S.md5f(D.__file__) == '7f777337aba1a619e5e75cf80e922865' and S.md5f(RF.__file__) == '1cfb4e1b40b6cc750676fdf48b241be3' and Z.HX == dict(dz=1.55, tex=.4, nxt=.2)
DRESS = dict(TEX=dict(dz=1., tex=.4, nxt=None), DEPTH=dict(dz=1.55, tex=1., nxt=.2), ALL=Z.HX); KIND = ('REAL', 'TEX', 'DEPTH', 'ALL', 'KEEP'); RD = ('PUB|511', 'RALLP_S|511', 'RALLP_S|512', 'RALLP_S|513'); BAT = range(5000, 5040); PAD = ((0, 0), (48, 48), (48, 48))
def readers(px, a2, torch): return {r: (Q.reader(511, px, a2, torch) if r[:3] == 'PUB' else RF.reader(int(r[-3:]), px, a2, torch)).eval() for r in RD}
class Dress:
    def __init__(s, m, Dt): s.m, s.D, s.c = m, Dt, {}
    def st(s, w, d):
        """median and spread of the whole window's papyrus in this dress, as r0211.hosts takes them"""
        if d == 'ALL' : return tuple(s.m.hs[w][1:])
        if (w, d) not in s.c: V, P = np.asarray(s.D.V(w)), np.asarray(s.D.P(w)); v = X.hostx(V, s.m.hs[w][0], **DRESS[d])[0][:, ::8, ::8][:, P[::8, ::8]]; a, q, b = np.percentile(v, [25, 50, 75]); s.c[w, d] = float(q), float(max(b - a, 1))
        return s.c[w, d]
    def on(s, V, w, d): return X.hostx(np.pad(V, PAD, 'reflect'), s.m.hs[w][0], **DRESS[d])[0][:, 48:-48, 48:-48]
    def pairs(s, k):
        """-> {kind: (24, 17, 128, 128)} = ink, twin 1, twin 2 of 8 pairs; outlines (8, 128, 128), donor windows; draws in r0211b.at's own order"""
        m = s.m; n = m.px.TR; z = np.linspace(-1, 1, m.px.NL, dtype=np.float32)[:, None, None]; O = {a: np.empty((24, 17, n, n), np.float32) for a in KIND}; Ks, W = [], []
        for j in range(8):
            Bg, blank, K, sd, P, E1, E2, i, r, dw = m.pair2(k, j); g, o, tl = r.standard_normal(3) * .1; q, f = int(r.integers(4)), r.random() < .5; w = m.real.w[i]; I, e, e2 = B.move(Bg, K, *P), B.move(Bg, K, *E1), B.move(Bg, K, *E2); wt = np.interp(sd, (0, 6), (1, 0)).astype(np.float32); two = {'REAL': (I, e, e2, m.real.st[i])}
            for d in DRESS: two[d] = (*(s.on(v, w, d) for v in (I, e, e2)), s.st(w, d))
            keep = lambda a, b: a + wt * (b.astype(np.float32) - a); two['KEEP'] = (*(keep(two['ALL'][v], two['DEPTH'][v]) for v in range(3)), s.st(w, 'ALL')); fl = lambda a: np.rot90(a, q, axes=(-2, -1))[..., ::-1] if f else np.rot90(a, q, axes=(-2, -1))
            for a in KIND:
                *vs, t = two[a]
                for v, V in enumerate(vs): O[a][3 * j + v] = fl((V.astype(np.float32) - t[0]) / t[1] * np.float32(np.exp(g)) + np.float32(o) + np.float32(tl) * z)
            Ks.append(fl(K).copy()); W.append(m.real.w[dw] if isinstance(dw, (int, np.integer)) else str(dw))
        return O, np.array(Ks), W
def world(): R2, px, a2, torch, Dt, TU, real = D.world(511); return px, a2, torch, B.Mix(511, px, Dt, TU, real), Dt
def score(ks, N, torch, dr):
    V = {f'{r}|{a}': [] for r in (*N, 'brightness 5-7', 'planted') for a in KIND}; g = []; t0 = time.time()
    for k in ks:
        O, K, W = dr.pairs(k); g += W
        for a in KIND:
            x = O[a]; U = {}
            with torch.no_grad():
                for r, net in N.items(): U[r] = np.concatenate([net(torch.from_numpy(np.ascontiguousarray(x[i:i + 4]))).numpy().reshape(-1, 128, 128) for i in range(0, 24, 4)])
            U['brightness 5-7'] = x[:, 5:8].mean(1); U['planted'] = np.stack([K[j // 3] * (j % 3 == 0) for j in range(24)]).astype(np.float32)
            for r, u in U.items(): V[f'{r}|{a}'] += [tuple(float(u[3 * j + v][K[j]].mean()) for v in range(3)) for j in range(8)]
        print(k, f'{(time.time() - t0) / (len(g) / 8):.0f} s a batch', time.strftime('%T'), file=sys.stderr, flush=True)
    return {q: np.array(v) for q, v in V.items()}, np.array(g)
_w = lambda a, b: (a > b) + .5 * (a == b)
won = lambda v: .5 * (_w(v[:, 0], v[:, 1]) + _w(v[:, 0], v[:, 2]))          # ink against both twins
twin = lambda v: _w(v[:, 2], v[:, 1])                                       # twin 2 against twin 1: .50 is right
def boot(x, g, a=.05, n_=4000): u, ix = np.unique(g, return_inverse=True); n, s = np.bincount(ix), np.bincount(ix, x); j = np.random.default_rng(930800).integers(0, len(u), (n_, len(u))); b = s[j].sum(1) / n[j].sum(1); return float(x.mean()), float(np.quantile(b, a / 2)), float(np.quantile(b, 1 - a / 2))
def table(V, g, say=print):
    W = {q: won(v) for q, v in V.items()}; N_ = {q: twin(v) for q, v in V.items()}; [w_.update({f'RALLP_S|{a}': np.mean([w_[f'RALLP_S|{s}|{a}'] for s in (511, 512, 513)], 0) for a in KIND}) for w_ in (W, N_)]; f = lambda t: f'{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]'; h = lambda t: f'{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]'; say(f'{len(g)} pairs, letters from {len(set(g))} windows; share of times the ink stands above its two bare twins, .50 = guessing. A learning check on the readers\' own training letters')
    for r in ('RALLP_S', *RD, 'brightness 5-7'): say(f'{r:15s}', ' | '.join(f'{a} {f(boot(W[f"{r}|{a}"], g))}' for a in KIND))
    say('twin 2 against twin 1, RALLP_S', ' | '.join(f'{a} {f(boot(N_[f"RALLP_S|{a}"], g, .0006))}' for a in KIND), '(99.94 %)'); c = [boot(N_[f'RALLP_S|{a}'], g, .0006) for a in KIND]; ok = all((W[f'planted|{a}'] == 1).all() and (N_[f'planted|{a}'] == .5).all() for a in KIND) and all(q[1] <= .5 <= q[2] for q in c); say('CONTROLS:', 'hold' if ok else 'FAILED, NO WORD'); w = {}
    for r in ('RALLP_S', 'PUB|511'):
        d = {q: boot(W[f'{r}|{a}'] - W[f'{r}|{b}'], g) for q, a, b in (('TEXTURE', 'REAL', 'TEX'), ('DEPTH', 'REAL', 'DEPTH'), ('GIVEN BACK', 'KEEP', 'ALL'))}; w[r] = {q: ('COSTS' if d[q][1] > 0 else 'COSTS LESS THAN .10' if d[q][2] < .1 else "CAN'T TELL") for q in ('TEXTURE', 'DEPTH')}; w[r]['GIVEN BACK'] = 'YES' if d['GIVEN BACK'][1] > 0 else 'NO, NOT BY .10' if d['GIVEN BACK'][2] < .1 else "CAN'T TELL"
        for q in d: say(f'  {r:8s} {dict(TEXTURE="weaker texture (and ink) takes", DEPTH="thinner sheet and nearer next sheet take").get(q, "full strength inside the outline gives back"):45s} {h(d[q])}', ('WORD: ' if r == 'RALLP_S' else 'beside, no word: ') + w[r][q] if ok else '')
    return w if ok else None
def part(i, n):
    i, n = int(i), int(n); f = f'{H}/out/STEP_part{i}of{n}.npz'; assert not os.path.exists(f), 'there already'; lock(); px, a2, torch, m, Dt = world(); torch.set_num_threads(int(os.environ['OMP_NUM_THREADS'])); ks = list(BAT)[i::n]; V, g = score(ks, readers(px, a2, torch), torch, Dress(m, Dt)); np.savez(f, g=g, ks=ks, code=S.md5f(ME), **V); print('PART DONE', i, n, len(g), 'pairs')
def lock(): L = open(f'{H}/LOCK_STEP.txt').read().splitlines(); assert any('[the checker' in l and 'LEARNING CHECK YES' in l and 'PASS' in l and S.md5f(ME) in l for l in L) and any('[the judge] ->' in l and 'LEARNING CHECK' in l for l in L), 'no word'
def read():
    import glob; lock(); P = [np.load(f) for f in sorted(glob.glob(f'{H}/out/STEP_part*of*.npz'))]; ks = sorted(int(k) for p in P for k in p['ks']); assert ks == list(BAT) and all(str(p['code']) == S.md5f(ME) for p in P), 'parts missing or of another code'; assert not os.path.exists(f'{H}/out/STEP_READ'), 'read already'; open(f'{H}/out/STEP_READ', 'w').write(time.strftime('%F %T')); V = {q: np.concatenate([p[q] for p in P]) for q in P[0].files if q not in ('g', 'ks', 'code')}; table(V, np.concatenate([p['g'] for p in P]))
def test():
    ok = []; say = lambda t, c: (ok.append(bool(c)), print('PASS' if c else 'FAIL', t, flush=True)); px, a2, torch, m, Dt = world(); dr = Dress(m, Dt); O, K, W = dr.pairs(4999); X_, Y = m.at(4999); say('REAL and ALL are the very crops of r0211d (REAL, REAL_H)', all(np.array_equal(O[a].reshape(8, 3, 17, 128, 128)[:, :2].reshape(16, 17, 128, 128), X_[B.SLOT[b][16:]]) for a, b in (('REAL', 'REAL'), ('ALL', 'REAL_H')))); say('the outline is the label', np.array_equal(K, Y[B.SLOT['REAL'][16:]][::2] == 1))
    d = lambda a: np.mean([(O[a][3 * j] - O[a][3 * j + 1])[4:9][:, K[j]].std() for j in range(8)]); print('     spread of ink view minus bare view inside the outline, layers 4 to 8:', {a: round(float(d(a)), 3) for a in KIND}); far = [cv2.distanceTransform((~K[j]).astype(np.uint8), cv2.DIST_L2, 5) > 40 for j in range(8)]; say('KEEP is ALL away from the outline, in all views', all(np.allclose(O['KEEP'][3 * j + v][:, far[j]], O['ALL'][3 * j + v][:, far[j]], atol=1e-5) for j in range(8) for v in (0, 1, 2)))
    ok.append(words()); print(sum(ok), 'of', len(ok), 'PASS')
def words():
    """the words on made-up answers; opens nothing"""
    from scipy.stats import norm; r = np.random.default_rng(5); g = np.array([f'w{i % 22}' for i in range(320)]); mk = lambda a, p: np.stack([norm.ppf(p) * 2 ** .5 + r.standard_normal(320), r.standard_normal(320), r.standard_normal(320)], 1)
    def world2(tex, dep): p = dict(REAL=.74, TEX=.74 - tex, DEPTH=.74 - dep, ALL=.74 - tex - dep, KEEP=.74 - dep); V = {f'{q}|{a}': mk(a, p[a]) for q in (*RD, 'brightness 5-7') for a in KIND}; V.update({f'planted|{a}': np.stack([np.ones(320), np.zeros(320), np.zeros(320)], 1) for a in KIND}); return V
    a = [table(world2(.19, 0), g, lambda *_: 0) for _ in range(100)]; b = [table(world2(0, .19), g, lambda *_: 0) for _ in range(100)]; n = lambda L, q, w: np.mean([x is not None and x['RALLP_S'][q] == w for x in L]); print('     thrown away by a control:', np.mean([x is None for x in a+b])); print('     made up, texture takes .19: TEXTURE COSTS', n(a, 'TEXTURE', 'COSTS'), 'DEPTH COSTS', n(a, 'DEPTH', 'COSTS'), 'GIVEN BACK', n(a, 'GIVEN BACK', 'YES'), '| depth takes .19: TEXTURE', n(b, 'TEXTURE', 'COSTS'), 'DEPTH', n(b, 'DEPTH', 'COSTS'), 'GIVEN BACK', n(b, 'GIVEN BACK', 'YES')); k = bool(n(a, 'TEXTURE', 'COSTS') > .9 and n(a, 'DEPTH', 'COSTS') < .1 and n(b, 'DEPTH', 'COSTS') > .9 and n(b, 'GIVEN BACK', 'YES') < .1); print('PASS' if k else 'FAIL', 'the words point to the planted cause', flush=True); return k
if __name__ == '__main__': dict(test=test, words=words, part=part, read=read)[sys.argv[1]](*sys.argv[2:])

"""lab endless seejoin.py (the test page): do readers 511-513 take new letters built out of real ink for ink, and their bare twins for bare? lab seen's letters, hosts, readers and score path (cuts.py f80eed1b, imported, unchanged).

Arms, all on the letter's near bare spot: own = the letter itself moved there whole (the yardstick), reb = the letter taken apart into cells of about 32 px, every cell taken 2 to 5 px beside its place, joined again, big = its outline filled with a few large pieces of other letters, mid = with pieces about 32 px wide, hard = big's pieces butted without any blending, new = a new outline, few large pieces. NAME_t = the bare twin of each."""
import sys, os, hashlib; av = sys.argv[1:]; sys.argv = ['cuts', 'none']; _f = 'LABS/seen/code/cuts.py'; _s = open(_f).read(); assert hashlib.md5(_s.encode()).hexdigest() == 'f80eed1b0d63ad41902aac3b08fe1b4d'; exec(_s.split("if __name__ ==")[0])
sys.path.insert(0, 'LABS/endless/code'); import join as Jn
HR = 'LABS/endless'; ARMS = ('own', 'reb', 'big', 'mid', 'hard', 'new'); NAMES = ['real', 'near', 'far1', 'far2'] + [a + t for a in ARMS for t in ('', '_t')]; SEED = 940000; PER = 20; PARTS_ = 6


def cells(sd, g, size=32):
    """the stroke and its rim in irregular cells of about size px, each 6 px wider than its own ground, so that neighbours overlap"""
    R = sd < Jn.RIM; q = np.argwhere(R); n = max(2, int(round(R.sum() / size ** 2))); c = q[g.choice(len(q), n, replace=False)].astype(float); yy, xx = np.mgrid[:128, :128]
    for _ in range(6): a = ((q[:, None] - c[None]) ** 2).sum(-1).argmin(1); c = np.array([q[a == k].mean(0) if (a == k).any() else c[k] for k in range(n)])
    d = np.sqrt((yy[..., None] - c[:, 0]) ** 2 + (xx[..., None] - c[:, 1]) ** 2); m = d.min(-1); return [R & (d[..., k] <= m + 12) for k in range(n)]


def rebuild(M, S, i, X, g):
    """the letter's own ink (X[0]) and its bare twin (X[2]) in cells, each cell shifted by 2 to 5 px"""
    A = cells(S.sd[i], g); o = []; sh = [tuple(int(v) for v in g.integers(2, 6, 2) * g.choice([-1, 1], 2)) for _ in A]
    for Z in (X[0], X[2]): C, L = M.join([np.ascontiguousarray(np.roll(Z, s, (0, 1))) for s in sh], A); o.append(M.lay(X[1], C, L, S.sd[i]))
    return o


def crops1(M, S, i):
    """-> crops in the order of NAMES, scored px of the letter's outline, of the new outline, notes"""
    X = np.moveaxis(S.x(i).astype(np.float32), 1, -1); N = S.x(i)[1]; st = S.st[S.win[i]]; sd = S.sd[i]; j = lambda k: [SEED, int(i), k]; pl = (S.place[i],); w = np.interp(sd, (0, 6), (1, 0)).astype(np.float32)[..., None]; own = [np.moveaxis(np.where(X[1] == 0, 0, np.clip(np.rint(X[1] + w * (Z - X[1])), 0, 255)), -1, 0).astype(np.uint8) for Z in (X[0], X[2])]
    reb = rebuild(M, S, i, X, np.random.default_rng(j(1))); a, b, i1 = M.make(N, st, sd, j(2), pl); c_, d, i2 = M.make(N, st, sd, j(3), pl, r=16); e, f, i3 = M.make(N, st, sd, j(2), pl, how='hard'); g = np.random.default_rng(j(4))
    for _ in range(200):
        sn, src = M.shape(g)
        if ((sn <= 0) & BOX).sum() >= 400 and all(M.place[q] != S.place[i] for q in src): break
    p, q, i4 = M.make(N, st, sn, j(5), pl); return np.stack([*S.x(i), *own, *reb, a, b, c_, d, e, f, p, q]).astype(np.float32), (sd <= 0) & BOX, (sn <= 0) & BOX, [len(z['pieces']) for z in (i1, i2, i4)] + [i4['empty']]


def run1(part, readers=None):
    import torch, resource; sys.path.insert(0, 'LABS/speed/check1'); import fastcpu; torch.set_num_threads(1); t0 = time.process_time(); ms = readers
    if ms is None:
        import proof as P; m5 = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest(); assert m5(fastcpu.__file__) == '6213c65aa7f6f2dc736f7f442eea0729'; fastcpu.on(); ms = {e: P.reader(e) for e in (511, 512, 513)}
    S = side(); M = Jn.Maker(); J = S.J[PER * part:PER * part + PER] if readers is None else S.J[:2]; A = {e: [] for e in ms}; I = []; t1 = 0; k4 = [k for k, n in enumerate(NAMES) if n.startswith('new')]; rest = [k for k in range(len(NAMES)) if k not in k4]
    for i in J:
        t = time.process_time(); V, K, Kn, info = crops1(M, S, i); t1 += time.process_time() - t; I.append(info)
        for e, (m, px) in ms.items():
            r = np.zeros((len(NAMES), 100), np.float32); lg = np.zeros(len(NAMES), np.float32)
            for ks, k in ((rest, K), (k4, Kn)): R, _, L = score(m, px.smooth, V[ks], [NAMES[q] for q in ks], [], S.st[S.win[i]], k, k); r[ks], lg[ks] = np.array(R), L
            A[e].append((r, lg))
    if readers is not None: return {e: np.array([a[0] for a in v]) for e, v in A.items()}
    np.savez(f'{HR}/out/tmp_S1_{part}.npz', names=np.array(NAMES), r=np.array([[a[0] for a in A[e]] for e in ms]), logit=np.array([[a[1] for a in A[e]] for e in ms]), idx=J, place=S.place[J], info=np.array(I), code=np.array([hashlib.md5(open(f, 'rb').read()).hexdigest() for f in (f'{HR}/code/join.py', f'{HR}/code/seejoin.py')])); os.replace(f'{HR}/out/tmp_S1_{part}.npz', f'{HR}/out/S1_{part}.npz')
    print('part', part, len(J), 'letters', len(NAMES), 'crops each', f'{time.process_time() - t0:.0f} core s, of it {t1:.0f} for making; peak GB', round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2), flush=True)


def read1(Z=None):
    """words as filed: controls first, then share of the yardstick for each arm, its twin beside it"""
    from read_clear import Boot
    if Z is None: f = [f'{HR}/out/S1_{p}.npz' for p in range(PARTS_)]; all(map(os.path.exists, f)) or sys.exit('parts missing'); z = [np.load(g) for g in f]; len({tuple(q['code']) for q in z}) == 1 or sys.exit('parts made by different code'); r, pl = np.concatenate([q['r'] for q in z], 1), np.concatenate([q['place'] for q in z]); I = np.concatenate([q['info'] for q in z])
    else: r, pl = Z; I = None
    n = {a: k for k, a in enumerate(NAMES)}; E = []
    for q in r: pool = np.sort(q[:, [n['near'], n['far1'], n['far2']]].ravel()); E.append((np.searchsorted(pool, q, 'left') + np.searchsorted(pool, q, 'right')).mean(-1) / 2 / len(pool))
    e = np.mean(E, 0); B = Boot(pl); base = e[:, [n['near'], n['far1'], n['far2']]].mean(1); d = lambda a, b: e[:, n[a]] - (base if b == 'bare' else e[:, n[b]]); ref = d('own', 'own_t'); sh = lambda v: (v.mean() / ref.mean(), *np.quantile((B.W @ v) / (B.W @ ref), (.025, .975))); T = '%4.0f %% [%.0f, %.0f]'; pc = lambda v: tuple(100 * q for q in sh(v)); tw = sh(d('own_t', 'bare')); ok = B(ref)[1] > 0 and -.25 < tw[1] and tw[2] < .25; out = {}
    print('letters', len(pl), 'places', len(set(pl)), '| yardstick own - its twin %+.3f [%+.3f, %+.3f]' % B(ref)[:3], '| its twin over bare papyrus', T % pc(d('own_t', 'bare')), '| CONTROLS', 'PASS' if ok else 'FAIL: NO WORDS'); print('share of a moved real letter: | letter over its twin | letter over bare papyrus | TWIN over bare papyrus | word')
    for a in ARMS:
        s, t = sh(d(a, a + '_t')), sh(d(a + '_t', 'bare')); w = 'NO WORD' if not ok else 'NO WORD: twin scores' if t[1] > .05 or t[2] > .25 else 'NO WORD: twin sinks' if t[1] < -.25 else 'LIKE REAL INK' if s[1] > .8 else 'SEEN' if s[1] > .5 else 'NOT SEEN' if s[2] < .25 else 'UNCLEAR'; out[a] = w; print(f'{a:5s}', '|', T % pc(d(a, a + '_t')), '|', T % pc(d(a, 'bare')), '|', T % pc(d(a + '_t', 'bare')), '|', w, '| twin exactly 0 within 5 %:', 'shown' if t[1] > -.05 and t[2] < .05 else 'not shown', '| readers', ' '.join('%+.2f/%+.2f' % ((q[:, n[a]] - q[:, n[a + '_t']]).mean() / ref.mean(), (q[:, n[a + '_t']] - q[:, :][:, [n['near'], n['far1'], n['far2']]].mean(1)).mean() / ref.mean()) for q in E))
    if I is not None: print('pieces a letter: big %.1f, mid %.1f, new %.1f; px left empty in new, most %d' % (*I[:, :3].mean(0), I[:, 3].max()))
    return ok, out


def test1(part):
    """three parts that don't need each other: crops | path (a stand-in reader through all arms) | words (made-up answers)"""
    ok = []; say = lambda t, c: (ok.append(bool(c)), print('PASS' if c else 'FAIL', t, flush=True)); h = {}; end = lambda: (print(part, sum(ok), 'of', len(ok), 'PASS'), sys.exit(0 if all(ok) else 1))
    if part == 'path': say('a stand-in reader runs through all arms', run1(0, {0: (lambda x: x[:, 9], type('P', (), dict(smooth=staticmethod(lambda p: p))))})[0].shape == (2, len(NAMES), 100)); end()
    S = side() if part == 'crops' else None; M = Jn.Maker() if S else None
    for i in S.J[:3] if S else ():
        V, K, Kn, info = crops1(M, S, i); D = dict(zip(NAMES, V)); N = S.x(i)[1]; sd = S.sd[i]; far = sd >= 6; h.setdefault('far', []).append(all((D[a + t][:, far] == N[:, far]).all() for a in ARMS[:-1] for t in ('', '_t'))); h.setdefault('own', []).append((D['own'][:, sd <= 0] == np.where(N == 0, 0, S.x(i)[0])[:, sd <= 0]).all()); h.setdefault('reb', []).append(.02 < (np.abs(D['reb'] - D['own'])[:, K] > 3).mean()); h.setdefault('other', []).append(np.abs(np.corrcoef(D['big'][9][K], D['own'][9][K])[0, 1]) < .5); h.setdefault('n', []).append(Kn.sum() >= 400); print('  pieces big, mid, new, px empty:', info)
    [say(t, all(h[k])) for k, t in (dict() if not S else dict(far='nothing changes from 6 px outside the outline', own='own is the letter itself inside', reb='the rebuilt letter is not simply the letter copied', other="big doesn't hold the letter's own px", n='the new outline can be scored')).items()]
    if S: end()
    g = np.random.default_rng(1); r = np.clip(g.normal(.4, .05, (3, 120, len(NAMES), 100)), 0, 1); [r.__setitem__((slice(None), slice(None), NAMES.index(a)), r[:, :, NAMES.index(a)] + v) for a, v in dict(real=.4, own=.4, reb=.4, big=.38, mid=.38, mid_t=.2, hard=.01).items()]; c_, o = read1((r, np.array([f'p{k % 60}' for k in range(120)]))); say('planted answers come back', c_ and o['reb'] == 'LIKE REAL INK' and o['mid'] == 'NO WORD: twin scores' and o['hard'] == 'NOT SEEN'); end()


if __name__ == '__main__': test1(av[1]) if av[0] == 'test' else read1() if av[0] == 'read' else run1(int(av[1]))

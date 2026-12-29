"""lab endless see3.py (the test page): letters out of SMALL pieces, so that no piece makes most of a letter. Letters, hosts, readers and score path as seejoin.py 5e0aa569 (imported, unchanged); maker join2.py with a cap on the reach of a piece and the finest pattern blended at the seams too.

Arms on the letter's near bare spot, each with its bare twin (_t): own = moved whole (yardstick) | c24, c16 = its outline from pieces reaching at most 24 / 16 px | h24 = c24's very pieces with join.py's hard cut of the finest pattern | n24 = a new outline, reach 24: THE MAIN ARM. near_n, far1_n, far2_n = the bare spots under the NEW outline."""
import sys; AV = sys.argv[1:]; sys.argv = ['seejoin', 'none']; import hashlib as _h; _t = open('LABS/endless/code/seejoin.py').read(); assert _h.md5(_t.encode()).hexdigest() == '5e0aa569c3c57ff4b36ad9357ab8a9e0'; exec(_t.split("\nif __name__ ==")[0]); import join2 as J2
ARM3 = ('c24', 'c16', 'h24', 'n24'); N3 = ['near', 'far1', 'far2', 'own', 'own_t', 'c24', 'c24_t', 'c16', 'c16_t', 'h24', 'h24_t', 'n24', 'n24_t', 'near_n', 'far1_n', 'far2_n']


def crops3(M, S, i):
    X = S.x(i); L, H, F1 = (np.moveaxis(X[k].astype(np.float32), 0, -1) for k in (0, 1, 2)); st = S.st[S.win[i]]; sd = S.sd[i]; pl = (S.place[i],); w = np.interp(sd, (0, 6), (1, 0)).astype(np.float32)[..., None]; own = [np.moveaxis(np.where(H == 0, 0, np.clip(np.rint(H + w * (Z - H)), 0, 255)), -1, 0) for Z in (L, F1)]; g = np.random.default_rng([950000, int(i), 4])
    for _ in range(200):
        sn, src = M.shape(g)
        if ((sn <= 0) & BOX).sum() >= 400 and all(M.place[q] != S.place[i] for q in src): break
    o, I = [], []
    for k, (d, c) in enumerate(((sd, 24), (sd, 16), (sd, 24), (sn, 24))):
        a, b, f = M.make(X[1], st, d, [950000, int(i), 0 if k == 2 else k], pl, cap=c, fine=0 if k == 2 else 1.); o += [a, b]; K = (d <= 0) & BOX; n = np.bincount(f['label'][K & (f['label'] >= 0)]); I += [(n > 0).sum(), n.max() / n.sum(), f['empty'] / (d < 6).sum()]
    return np.stack([X[1], X[2], X[3], *own, *o, X[1], X[2], X[3]]).astype(np.float32), (sd <= 0) & BOX, (sn <= 0) & BOX, I


def run3(part, readers=None):
    import torch, resource; sys.path.insert(0, 'LABS/speed/check1'); import fastcpu; torch.set_num_threads(1); t0 = time.process_time(); ms = readers
    if ms is None: import proof as P; assert _h.md5(open(fastcpu.__file__, 'rb').read()).hexdigest() == '6213c65aa7f6f2dc736f7f442eea0729'; fastcpu.on(); ms = {e: P.reader(e) for e in (511, 512, 513)}
    S = side(); M = J2.Maker(); J = S.J[PER * part:PER * part + PER] if readers is None else S.J[:2]; A = {e: [] for e in ms}; I = []; kn = [k for k, n in enumerate(N3) if n.startswith('n24') or n.endswith('_n')]; ko = [k for k in range(len(N3)) if k not in kn]
    for i in J:
        V, K, Kn, info = crops3(M, S, i); I.append(info)
        for e, (m, px) in ms.items():
            r = np.zeros((len(N3), 100), np.float32); lg = np.zeros(len(N3), np.float32)
            for ks, k in ((ko, K), (kn, Kn)): R, _, L = score(m, px.smooth, V[ks], [N3[q] for q in ks], [], S.st[S.win[i]], k, k); r[ks], lg[ks] = np.array(R), L
            A[e].append((r, lg))
    if readers is not None: return {e: np.array([a[0] for a in v]) for e, v in A.items()}
    c = [_h.md5(open(f'{HR}/code/{f}.py', 'rb').read()).hexdigest() for f in ('join2', 'see3')]; np.savez(f'{HR}/out/tmp_S3_{part}.npz', names=np.array(N3), r=np.array([[a[0] for a in A[e]] for e in ms]), logit=np.array([[a[1] for a in A[e]] for e in ms]), idx=J, place=S.place[J], info=np.array(I, float), code=np.array(c)); os.replace(f'{HR}/out/tmp_S3_{part}.npz', f'{HR}/out/S3_{part}.npz'); print('part', part, len(J), 'letters', f'{time.process_time() - t0:.0f} core s, peak GB', round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2), flush=True)


def read3(Z=None):
    from read_clear import Boot
    if Z is None: z = [np.load(f'{HR}/out/S3_{p}.npz') for p in range(PARTS_)]; assert len({tuple(q['code']) for q in z}) == 1; r, lg = (np.concatenate([q[k] for q in z], 1) for k in ('r', 'logit')); pl, I = (np.concatenate([q[k] for q in z]) for k in ('place', 'info'))
    else: r, lg, pl = Z; I = None
    n = {a: k for k, a in enumerate(N3)}; E = []
    for q in r: pool = [np.sort(q[:, [n[a + s] for a in ('near', 'far1', 'far2')]].ravel()) for s in ('', '_n')]; E.append(np.stack([(lambda p, v: (np.searchsorted(p, v, 'left') + np.searchsorted(p, v, 'right')).mean(-1) / 2 / len(p))(pool[int(a.startswith('n24') or a.endswith('_n'))], q[:, k]) for a, k in n.items()], 1))
    B = Boot(pl); out = {}
    for what, e in (('RANK, the filed score', np.mean(E, 0)), ('LOGIT, beside it, no word: does not saturate', lg.mean(0))):
        bare = lambda a: e[:, [n[b + ('_n' if a.startswith('n24') else '')] for b in ('near', 'far1', 'far2')]].mean(1); ref = e[:, n['own']] - e[:, n['own_t']]; sh = lambda v: (v.mean() / ref.mean(), *np.quantile((B.W @ v) / (B.W @ ref), (.025, .975))); f = lambda s: '%4.0f %% [%.0f, %.0f]' % tuple(100 * v for v in s); t0 = sh(e[:, n['own_t']] - bare('own')); ok = B(ref)[1] > 0 and -.25 < t0[1] and t0[2] < .25; print(f'{what}: yardstick %+.3f [%+.3f, %+.3f]' % B(ref)[:3], '| its twin over bare', f(t0), '| CONTROLS', 'PASS' if ok else 'FAIL: NO WORDS')
        for a in ARM3:
            s, u, t = sh(e[:, n[a]] - e[:, n[a + '_t']]), sh(e[:, n[a]] - bare(a)), sh(e[:, n[a + '_t']] - bare(a)); lo = min(s[1], u[1]); w = 'NO WORD' if not ok else 'NO WORD: twin scores' if t[1] > .05 or t[2] > .25 else 'NO WORD: twin sinks' if t[1] < -.25 else 'LIKE REAL INK' if lo > .8 else 'SEEN' if lo > .5 else 'NOT SEEN' if s[2] < .25 else 'UNCLEAR'; print(f'  {a} | over its twin', f(s), '| over bare', f(u), '| TWIN over bare', f(t), '|' + (f" {w} | twin 0 within 5 %: {'shown' if t[1] > -.05 and t[2] < .05 else 'not shown'}" if what[0] == 'R' else '')); out.setdefault(a, w)
    if I is not None: print('pieces under the scored px / biggest piece / px left empty:', {a: (round(I[:, 3 * k].mean(), 1), f'{I[:, 3 * k + 1].mean():.0%}', f'mean {I[:, 3 * k + 2].mean():.2%}, most {I[:, 3 * k + 2].max():.1%}') for k, a in enumerate(ARM3)})
    return ok, out


def test3():
    ok = []; say = lambda t, c: (ok.append(bool(c)), print('PASS' if c else 'FAIL', t, flush=True)); say('a stand-in reader runs through all arms', run3(0, {0: (lambda x: x[:, 9], type('P', (), dict(smooth=staticmethod(lambda p: p))))})[0].shape == (2, len(N3), 100)); g = np.random.default_rng(1); r = np.clip(g.normal(.4, .05, (3, 120, len(N3), 100)), 0, 1); [r.__setitem__((slice(None), slice(None), N3.index(a)), r[:, :, N3.index(a)] + v) for a, v in dict(own=.4, c24=.38, c16=.38, c16_t=.2, h24=.07, n24=.01).items()]; c, o = read3((r, r.mean(-1), np.array([f'p{k % 60}' for k in range(120)]))); say('planted answers come back', c and o == dict(c24='LIKE REAL INK', c16='NO WORD: twin scores', h24='SEEN', n24='NOT SEEN')); print(sum(ok), 'of', len(ok), 'PASS'); sys.exit(0 if all(ok) else 1)


if __name__ == '__main__': test3() if AV[0] == 'test' else read3() if AV[0] == 'read' else run3(int(AV[1]))

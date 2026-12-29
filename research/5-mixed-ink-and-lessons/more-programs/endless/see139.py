"""lab endless see139.py (the test page): SEE3's main arm on scroll 0139, whose scan is of 0211's kind. Donors, outlines and hosts: join139's bank (213 letters, 22 windows, 21 places, labels moved onto the ink). Maker join2.py, cap 24, fine 1. Readers R2AR 511-513 and the score path of seejoin.py 5e0aa569: THEY LEARNED FROM 0139, so this is a check of the joining on this papyrus, never a test on unseen ink.

A letter goes to ONE bare spot at another place (the host). Arms there, each with its bare twin (_t): own = moved whole (yardstick) | c24 = its outline from pieces of other letters | n24 = a new outline. near = the host untouched, far1, far2 = two more bare spots at other places; the same three under the new outline: _n."""
import sys; AX = sys.argv[1:]; sys.argv = ['see3', 'none']; exec(open('LABS/endless/code/see3.py').read().split("\nif __name__ ==")[0]); import join139 as J9
N3 = ['near', 'far1', 'far2', 'own', 'own_t', 'c24', 'c24_t', 'n24', 'n24_t', 'near_n', 'far1_n', 'far2_n']; ARM3 = ('c24', 'n24'); HOW = dict(cap=24, fine=1.)


class M139(J2.Maker):
    def __init__(s): super().__init__(J9.BANK); z = np.load(J9.BANK); f = {a: np.load(a, mmap_mode='r') for a in set(z['store'].astype(str))}; s.V = [f[a][b] for a, b in zip(z['store'].astype(str), z['srow'])]


def pick(M):
    """letters with 400 to half of the scored box under ink and whole scan, at most 8 a place, in a fixed order"""
    r = np.random.default_rng(960000); n = {}; o = []
    for j in r.permutation(M.n):
        K = (M.sd[j][56:184, 56:184] <= 0) & BOX; p = M.place[j]
        if K.sum() >= 400 and (M.px(M.w[j], *(M.yx[j] - 64), 0) > 0).all() and n.get(p, 0) < 8: n[p] = n.get(p, 0) + 1; o.append(int(j))
    return o[:120]


def crops9(M, j):
    g = np.random.default_rng([960001, j]); sd = M.sd[j][56:184, 56:184].astype(np.float32) / 8; R = sd < J2.RIM; S = []
    for _ in range(300):
        sn, src = M.shape(g)
        if ((sn <= 0) & BOX).sum() >= 400 and all(M.place[q] != M.place[j] for q in src): break
    both = R | (sn < J2.RIM)
    for _ in range(400):
        w = int(g.integers(len(M.wins))); q = [M.place[j], *(M.wplace[s[0]] for s in S)]
        if M.wplace[w] in q: continue
        v, y, x = M.bare_at(w, both, 0, g, avoid=q); X = M.px(v, y, x, 0)
        if (X > 0).all(): S.append((v, X))
        if len(S) == 3: break
    else: raise AssertionError('no three bare spots')
    (v, H), b, c = S; q = tuple(M.q[v]); h = np.moveaxis(H, -1, 0).astype(np.uint8); pl = (M.wplace[v],); o, I = [], []; a, t, _ = M.make(h, q, sd, [960002, j, 9], pl, pieces=[(j, 56, 56, 0, R)]); o += [a, t]
    for k, d in enumerate((sd, sn)): a, t, f = M.make(h, q, d, [960002, j, k], (*pl, M.place[j]), **HOW); K = (d <= 0) & BOX; n = np.bincount(f['label'][K & (f['label'] >= 0)]); o += [a, t]; I += [(n > 0).sum(), n.max() / n.sum(), f['empty'] / (d < 6).sum()]
    far = [np.moveaxis(M.scale(X, w, q), -1, 0) for w, X in (b, c)]; return np.stack([h, *far, *o, h, *far]).astype(np.float32), (sd <= 0) & BOX, (sn <= 0) & BOX, I, q


def run9(part, readers=None):
    import torch, resource; sys.path.insert(0, 'LABS/speed/check1'); import fastcpu; torch.set_num_threads(1); t0 = time.process_time(); ms = readers
    if ms is None: import proof as P; assert _h.md5(open(fastcpu.__file__, 'rb').read()).hexdigest() == '6213c65aa7f6f2dc736f7f442eea0729'; fastcpu.on(); ms = {e: P.reader(e) for e in (511, 512, 513)}
    M = M139(); J = pick(M); J = J[part::PARTS_] if readers is None else J[:2]; kn = [k for k, n in enumerate(N3) if n.startswith('n24') or n.endswith('_n')]; ko = [k for k in range(len(N3)) if k not in kn]; r = np.zeros((len(ms), len(J), len(N3), 100), np.float32); lg = np.zeros(r.shape[:3], np.float32); I = []
    for q, j in enumerate(J):
        V, K, Kn, info, st = crops9(M, j); I.append(info)
        for e, (m, px) in enumerate(ms.values()):
            for ks, k in ((ko, K), (kn, Kn)): R, _, L = score(m, px.smooth, V[ks], [N3[z] for z in ks], [], st, k, k); r[e, q, ks], lg[e][q, ks] = np.array(R), L
    if readers is not None: return r
    c = [_h.md5(open(f'{HR}/code/{f}.py', 'rb').read()).hexdigest() for f in ('join2', 'see3', 'join139', 'see139')]; np.savez(f'{HR}/out/tmp_S5_{part}.npz', r=r, logit=lg, idx=J, place=M.place[J], info=np.array(I, float), code=np.array(c)); os.replace(f'{HR}/out/tmp_S5_{part}.npz', f'{HR}/out/S5_{part}.npz'); print('part', part, len(J), 'letters', f'{time.process_time() - t0:.0f} core s, peak GB', round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2), flush=True)


def read9():
    z = [np.load(f'{HR}/out/S5_{p}.npz') for p in range(PARTS_)]; assert len({tuple(q['code']) for q in z}) == 1; r, lg = (np.concatenate([q[k] for q in z], 1) for k in ('r', 'logit')); pl, I = (np.concatenate([q[k] for q in z]) for k in ('place', 'info')); print('0139, readers that LEARNED FROM 0139. Letters', len(pl), 'places', len(set(pl))); read3((r, lg, pl)); print('pieces, biggest piece, mean and most left empty:', {a: (round(I[:, 3 * k].mean(), 1), round(I[:, 3 * k + 1].mean(), 2), round(I[:, 3 * k + 2].mean(), 4), round(I[:, 3 * k + 2].max(), 4)) for k, a in enumerate(ARM3)})


def test9():
    ok = []; say = lambda t, c: (ok.append(bool(c)), print('PASS' if c else 'FAIL', t, flush=True)); M = M139(); J = pick(M); print('letters', len(J), 'places', len(set(M.place[J])))
    for j in J[:4]: V, K, Kn, I, q = crops9(M, j); D = dict(zip(N3, V)); sd = M.sd[j][56:184, 56:184] / 8.; far = sd >= 6; own = np.moveaxis(M.scale(M.px(M.w[j], *(M.yx[j] - 64), 0), M.w[j], q), -1, 0); ok += [all((D[a][:, far] == D['near'][:, far]).all() for a in ('own', 'own_t', 'c24', 'c24_t')), np.abs(D['own'] - own)[:, K].max() <= 1, np.abs(np.corrcoef(D['c24'][9][K], D['own'][9][K])[0, 1]) < .6, np.array_equal(D['near'], D['near_n'])]
    say('per letter: untouched outside, own is the letter itself, c24 is not, same bare spots under both outlines', all(ok)); say('a stand-in reader runs through all arms', run9(0, {0: (lambda x: x[:, 9], type('P', (), dict(smooth=staticmethod(lambda p: p))))}).shape == (1, 2, len(N3), 100)); print(sum(map(bool, ok)), 'of', len(ok), 'PASS'); sys.exit(0 if all(ok) else 1)


if __name__ == '__main__': test9() if AX[0] == 'test' else read9() if AX[0] == 'read' else run9(int(AX[1]))

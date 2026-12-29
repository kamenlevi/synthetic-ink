"""lab ink0211 dose.py (the test page): the ranking test's pairs with the difference between the two views made k times as strong. How strong would 0139's ink have to be for the start reader to see it? Learning-side check on training letters, never a score. No training.
Ink pairs: view 0 = twin + k * (ink view - twin). Bare control: two bare patches, the first = second + k * (first - second): the same stronger pattern without any ink. The number that counts is ink pairs won minus bare pairs won at the same k.
dose.py test | part I (0..3: ten batches each, may run side by side; saves out/DOSE_I.npz, prints no number) | read (joins the four parts, once). part and read need LOCK_DOSE.txt: the judge's yes and the checker's PASS with this file's md5"""
import os, sys, time; WHAT = sys.argv[1]; I = int(sys.argv[2]) if len(sys.argv) > 2 else 0; sys.argv = ['rank.py', 'none']; H = 'LABS/ink0211'; sys.path.insert(0, f'{H}/code'); import rank as R, numpy as np; B, S = R.B, R.S
RK = '726519c9647e840d6583567ef03866a0'; assert S.md5f(R.__file__) == RK; KS = (1, 2, 4); KIND = ('REAL', 'REAL_H', 'NONE_H'); RD = ('START', 'REAL_H')
def strong(x, k):
    """(16, 17, h, w), views 0 / 1 of 8 pairs -> view 0's difference from view 1 times k"""
    o = x.copy(); o[::2] = x[1::2] + k * (x[::2] - x[1::2]); return o
def score(ks):
    R2, px, a2, torch, D_, TU, real = R.D.world(511); torch.set_num_threads(int(R.T)); m = B.Mix(511, px, D_, TU, real); N = R.readers(px, a2, torch); p0, w = m.pair2, []
    def pair2(k, j): q = p0(k, j); w.append(real.w[q[-1]]); return q
    m.pair2 = pair2; V = {(r, a, d): [] for r in RD for a in KIND for d in KS}; t0 = time.time()
    for k in ks:
        X, Y = m.at(k); K = (Y[B.SLOT['REAL'][16:]] == 1)[::2]
        for a in KIND:
            x = X[B.SLOT[a][16:]]; ref = {}
            for d in KS:
                z = strong(x, d)
                for r in RD:
                    q = range(0, 16, 2) if d > 1 else range(16)          # view 1 is the same at every k: read once
                    with torch.no_grad(): u = np.concatenate([N[r](torch.from_numpy(np.ascontiguousarray(z[list(q)[i:i + 4]]))).numpy().reshape(-1, 128, 128) for i in range(0, len(q), 4)])
                    if d == 1: ref[r] = [float(u[2 * j + 1][K[j]].mean()) for j in range(8)]; u = u[::2]
                    V[r, a, d] += [(float(u[j][K[j]].mean()), ref[r][j]) for j in range(8)]
        print(k, f'{(time.time() - t0) / (k - ks[0] + 1):.1f} s a batch', time.strftime('%T'), file=sys.stderr, flush=True)
    return V, np.array(w)
def table(V, g):
    f = lambda t: f'{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]'; W = {q: R.won(v) for q, v in V.items()}; print(f'{len(g)} pairs, letters from {len(set(g))} windows; share of pairs won, .50 = guessing')
    for r in RD:
        for a in KIND: print(f'{r:7s} {a:7s}', ' | '.join(f'x{d} {R.boot(W[r, a, d], g)[0]:.3f} [{R.boot(W[r, a, d], g)[1]:.3f}, {R.boot(W[r, a, d], g)[2]:.3f}]' for d in KS))
    for r in RD:
        for a in ('REAL', 'REAL_H'):
            if a == 'REAL': continue                                       # NONE_H is 0211-like, so only REAL_H has a fair bare control
            e = {d: R.boot(W[r, a, d] - W[r, 'NONE_H', d], g, a=.05 / 3) for d in KS}; s = [d for d in KS if e[d][1] > 0]; print(f'{r}: ink minus bare, both k times as strong:', ' | '.join(f'x{d} {f(e[d])}' for d in KS), '| WORD:', f'SEES IT FROM x{s[0]}' if s and all(d in s for d in KS if d >= s[0]) else 'NOT SHOWN AT ANY STRENGTH' if not s else 'UNEVEN, NO WORD')
if WHAT == 'test':
    r = np.random.default_rng(1); x = r.normal(0, 1, (16, 17, 8, 8)).astype(np.float32); assert np.allclose(strong(x, 1), x, atol=1e-5) and (strong(x, 4)[1::2] == x[1::2]).all() and np.allclose(strong(x, 4)[::2] - x[1::2], 4 * (x[::2] - x[1::2]), atol=1e-5)
    g = np.repeat(np.arange(40), 8)
    for nm, c in (('sees ink from x2', 1), ('fooled by any strong pattern', 0)): print('--- made-up:', nm); table({(q, a, d): np.stack([r.normal((.45 * (d - 1)) * (a != 'NONE_H') * c + .45 * (d - 1) * (1 - c), 1, 320), np.zeros(320)], 1) for q in RD for a in KIND for d in KS}, g)
    print('SELFTEST OK')
if WHAT in ('part', 'read'): L = open(f'{H}/LOCK_DOSE.txt').read().splitlines(); me = S.md5f(os.path.abspath(__file__)); assert any('[the judge]' in l for l in L) and any('[the checker]' in l and 'PASS' in l and me in l for l in L), 'no word'
if WHAT == 'part':
    o = f'{H}/out/DOSE_{I}.npz'; assert I in range(4) and not os.path.exists(o), 'made already'; V, g = score(range(3000 + 10 * I, 3010 + 10 * I)); np.savez(o, g=g, code=me, **{f'{r}|{a}|{d}': np.array(v) for (r, a, d), v in V.items()}); print('PART DONE', I, len(g), 'pairs')
if WHAT == 'read':
    assert not os.path.exists(f'{H}/out/DOSE.npz'), 'read already'; P = [np.load(f'{H}/out/DOSE_{i}.npz') for i in range(4)]; assert all(str(p['code']) == me and len(p['g']) == 80 for p in P); g = np.concatenate([p['g'] for p in P]); V = {(r, a, d): np.concatenate([p[f'{r}|{a}|{d}'] for p in P]) for r in RD for a in KIND for d in KS}; assert all(len(v) == 320 for v in V.values()); np.savez(f'{H}/out/DOSE.npz', g=g, **{f'{r}|{a}|{d}': v for (r, a, d), v in V.items()}); table(V, g)

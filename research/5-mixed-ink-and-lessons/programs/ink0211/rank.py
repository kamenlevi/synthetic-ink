"""lab ink0211 rank.py (the test page): how often does a reader's mean output inside the outline stand higher in the ink view than in its bare twin? Learning check on training letters, never a score.
rank.py test N | fake | read (once, needs LOCK_RANK.txt: the judge's yes and the checker's PASS with this file's md5) -> out/READ_RANK.txt, out/RANK.npz"""
import os, sys, json, time; os.environ['ARMS'] = 'REAL,REAL_H,NONE_H,OWN_H'; os.environ.pop('STREAM', None); T = os.environ.get('RANK_THREADS', '2')
for v in ('OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ[v] = T
H = 'LABS/ink0211'; sys.path.insert(0, f'{H}/code'); import numpy as np, r0211d as D; B, Q, S = D.B, D.Z.Q, D.S
assert S.md5f(D.__file__) == '7f777337aba1a619e5e75cf80e922865'; KIND = list(B.ARMS); RD = ('START', 'REAL_H', 'NONE_H', 'OWN_H'); STAND = ('planted ink', 'outline only', 'brightness 5-7')
def readers(px, a2, torch):
    o = {}
    for r in RD:
        n = Q.reader(511, px, a2, torch)
        if r != 'START': f = f'{H}/big/r0211d_main/{r}_p511'; assert S.md5f(f + '.pt') == json.load(open(f + '.json'))['weights']; n.load_state_dict(torch.load(f + '.pt', map_location='cpu', weights_only=True))
        n.eval(); o[r] = n
    return o
def score(ks):
    R2, px, a2, torch, D_, TU, real = D.world(511); torch.set_num_threads(int(T)); m = B.Mix(511, px, D_, TU, real); N = readers(px, a2, torch); don = []; p0 = m.pair2
    def pair2(k, j): q = p0(k, j); don.append((k, j, q[-1])); return q
    m.pair2 = pair2; V = {(r, a): [] for r in RD + STAND for a in KIND}; t0 = time.time()
    for k in ks:
        X, Y = m.at(k); K = Y[B.SLOT['REAL'][16:]] == 1; K = K[::2]                      # one outline a pair, turned like its crops
        for a in KIND:
            x = X[B.SLOT[a][16:]]; y = Y[B.SLOT[a][16:]]; U = {}
            with torch.no_grad():
                for r in RD: U[r] = np.concatenate([N[r](torch.from_numpy(np.ascontiguousarray(x[i:i + 4]))).numpy().reshape(-1, 128, 128) for i in range(0, 16, 4)])
            U['planted ink'] = (y == 1).astype(np.float32); U['outline only'] = np.repeat(K, 2, 0).astype(np.float32); U['brightness 5-7'] = x[:, 5:8].mean(1)
            for r, u in U.items(): V[r, a] += [(float(u[2 * j][K[j]].mean()), float(u[2 * j + 1][K[j]].mean())) for j in range(8)]
        print(k, f'{(time.time() - t0) / (k - ks[0] + 1):.1f} s a batch', time.strftime('%T'), file=sys.stderr, flush=True)
    assert [d[:2] for d in don] == [(k, j) for k in ks for j in range(8)]; return V, np.array([real.w[d[2]] for d in don])
won = lambda v: (lambda q: (q[:, 0] > q[:, 1]) + .5 * (q[:, 0] == q[:, 1]))(np.array(v))
def boot(x, g, B_=4000, a=.05):
    u, ix = np.unique(g, return_inverse=True); n, s = np.bincount(ix), np.bincount(ix, x); j = np.random.default_rng(930700).integers(0, len(u), (B_, len(u))); b = s[j].sum(1) / n[j].sum(1); return float(x.mean()), float(np.quantile(b, a / 2)), float(np.quantile(b, 1 - a / 2))
def table(V, g):
    f = lambda t: f'{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]'; W = {q: won(v) for q, v in V.items()}; print(f'{len(g)} pairs, letters from {len(set(g))} windows; share of pairs won, .50 = guessing')
    for r in RD + STAND: print(f'{r:15s}', ' | '.join(f'{a} {boot(W[r, a], g)[0]:.3f} [{boot(W[r, a], g)[1]:.3f}, {boot(W[r, a], g)[2]:.3f}]' for a in KIND))
    c1 = boot(W['START', 'NONE_H'], g, a=.003); C = c1[1] <= .5 <= c1[2], all((W['planted ink', a] == 1).all() for a in KIND if a != 'NONE_H'), all((W['outline only', a] == .5).all() for a in KIND); print('CONTROLS: two bare patches hold .50 (99.7 % range)', C[0], '| planted ink wins all', C[1], '| outline alone .50', C[2])
    a, b, c = boot(W['REAL_H', 'REAL_H'] - W['START', 'REAL_H'], g), boot(W['REAL_H', 'REAL_H'] - W['NONE_H', 'REAL_H'], g), boot(W['START', 'REAL'] - W['START', 'REAL_H'], g); s = boot(W['START', 'REAL_H'], g); print('on REAL_H pairs: reader REAL_H minus START', f(a), '| minus reader NONE_H', f(b), '| START: REAL minus REAL_H', f(c))
    if not all(C): print('NO WORD: a control failed'); return
    print('WORD 1, did the training teach moved ink:', 'YES' if a[1] > 0 and b[1] > 0 else 'NO, NOT BY .10' if a[2] < .1 else "CAN'T TELL"); print('WORD 2, did the start reader see it already:', 'YES' if s[1] > .5 else 'NOT SHOWN'); print('WORD 3, does the 0211-like step hide it:', 'YES' if c[1] > 0 else 'NO, NOT BY .10' if c[2] < .1 else "CAN'T TELL")
if sys.argv[1] == 'test':
    V, g = score(range(2000, 2000 + int(sys.argv[2]))); W = {q: won(v) for q, v in V.items()}; print('planted ink wins all', all((W['planted ink', a] == 1).all() for a in KIND if a != 'NONE_H'), '| outline alone', {float(W['outline only', a].mean()) for a in KIND}, '| finite', all(np.isfinite(v).all() for v in map(np.array, V.values())), '| windows', len(set(g)))          # no reader's number is printed
if sys.argv[1] in ('test', 'fake'):
    r = np.random.default_rng(0); g = np.repeat(np.arange(40), 8); F = {(q, a): np.stack([r.normal(.5 * (q == 'REAL_H') + (q == 'planted ink'), .01 if q == 'planted ink' else 1, 320), np.zeros(320) if q != 'outline only' else np.zeros(320)], 1) for q in RD + STAND for a in KIND}
    for a in KIND: F['outline only', a][:] = 0; F['START', a] = r.normal(0, 1, (320, 2)); F['NONE_H', a] = r.normal(0, 1, (320, 2))
    print('--- made-up readers: REAL_H learned (about .69), the others guess'); table(F, g)
if sys.argv[1] == 'read':
    L = open(f'{H}/LOCK_RANK.txt').read().splitlines(); me = S.md5f(os.path.abspath(__file__)); assert any('[the judge]' in l for l in L) and any('[the checker]' in l and 'PASS' in l and me in l for l in L), 'no word'; assert not os.path.exists(f'{H}/out/RANK.npz'), 'read already'
    V, g = score(range(1000, 1040)); np.savez(f'{H}/out/RANK.npz', g=g, **{f'{r}|{a}': np.array(v) for (r, a), v in V.items()}); table(V, g)

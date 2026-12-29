"""lab ink0211 starts.py (the test page): the ranking test's count, without any training, for three families of finished start readers: how often is the answer higher on moved 0139 ink than on its bare twin? A learning check on their own training letters, never a score; it chooses no reader.
starts.py test | part I (0..3, ten batches each, side by side; saves out/STARTS_I.npz, prints no number) | read (joins, once). part and read need LOCK_STARTS.txt: a verifier's LEARNING CHECK YES with PASS and this file's md5, and the judge's line on small yeses"""
import os, sys, time; WHAT = sys.argv[1]; I = int(sys.argv[2]) if len(sys.argv) > 2 else 0; sys.argv = ['rank.py', 'none']; H = 'LABS/ink0211'; sys.path.insert(0, f'{H}/code'); import rank as R, r0211f as F2, numpy as np; B, S, Q = R.B, R.S, R.Q
assert S.md5f(R.__file__) == '726519c9647e840d6583567ef03866a0'; FAM = ('PUB', 'RALLP_S', 'R2AR'); BB = (511, 512, 513); KIND = ('REAL', 'REAL_H', 'NONE_H', 'OWN_H'); AR = 'LABS/first_painters/data/pod_out/r2-ar-{0}/out/T3__R2AR__0B__s{0}.pt'
def r2ar(bb, px, a2, torch): sys.path.insert(0, 'LABS/learned/code'); import ast; T = open('LABS/learned/code/proof.py').read(); i = T.index('AR = {'); M = ast.literal_eval(T[i + 5:T.index('}', i) + 1]); f = AR.format(bb); assert S.md5f(f) == M[bb]; n = px.build_net(a2.NETS['HS']); n.load_state_dict(torch.load(f, map_location='cpu', weights_only=True)); return n.eval()
LOAD = dict(PUB=lambda *a: F2.old(*a), RALLP_S=F2.reader, R2AR=r2ar)
def nets(px, a2, torch): return {(f, b): LOAD[f](b, px, a2, torch) for f in FAM for b in BB}
def score(ks):
    R2, px, a2, torch, D_, TU, real = R.D.world(511); torch.set_num_threads(int(R.T)); m = B.Mix(511, px, D_, TU, real); N = nets(px, a2, torch); p0, w = m.pair2, []
    def pair2(k, j): q = p0(k, j); w.append(real.w[q[-1]]); return q
    m.pair2 = pair2; V = {(r, a): [] for r in N for a in KIND}; t0 = time.time()
    for k in ks:
        X, Y = m.at(k); K = (Y[B.SLOT['REAL'][16:]] == 1)[::2]
        for a in KIND:
            x = X[B.SLOT[a][16:]]
            for r, n in N.items():
                with torch.no_grad(): u = np.concatenate([n(torch.from_numpy(np.ascontiguousarray(x[i:i + 4]))).numpy().reshape(-1, 128, 128) for i in range(0, 16, 4)])
                V[r, a] += [(float(u[2 * j][K[j]].mean()), float(u[2 * j + 1][K[j]].mean())) for j in range(8)]
        print(k, f'{(time.time() - t0) / (k - ks[0] + 1):.1f} s a batch', time.strftime('%T'), file=sys.stderr, flush=True)
    return V, np.array(w)
def table(V, g):
    f = lambda t: f'{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]'; W = {(q, a): np.mean([R.won(V[(q, b), a]) for b in BB], 0) for q in FAM for a in KIND}; print(f'{len(g)} pairs, letters from {len(set(g))} windows; share of pairs won, mean of three starts, .50 = guessing')
    for q in FAM: print(f'{q:8s}', ' | '.join(f'{a} {R.boot(W[q, a], g)[0]:.3f} [{R.boot(W[q, a], g)[1]:.3f}, {R.boot(W[q, a], g)[2]:.3f}] starts {[round(float(R.won(V[(q, b), a]).mean()), 3) for b in BB]}' for a in KIND))
    bad = [q for q in FAM if not (lambda c: c[1] <= .5 <= c[2])(R.boot(W[q, 'NONE_H'], g, a=.003))]
    if bad: print('NO WORD: two bare patches do not hold .50 for', bad); return
    for q in FAM: c = R.boot(W[q, 'REAL_H'], g, a=.05 / 3); print(q, 'moved 0139 ink on 0211-like papyrus:', 'SEES IT' if c[1] > .5 else 'NOT SHOWN', f'{c[0]:.3f} [{c[1]:.3f}, {c[2]:.3f}] | 0211-like step costs (REAL minus REAL_H)', f(R.boot(W[q, 'REAL'] - W[q, 'REAL_H'], g)))
    print('print, no word: RALLP_S minus PUB', f(R.boot(W['RALLP_S', 'REAL_H'] - W['PUB', 'REAL_H'], g)), '| R2AR minus PUB', f(R.boot(W['R2AR', 'REAL_H'] - W['PUB', 'REAL_H'], g)))
if WHAT == 'test':
    R2, px, a2, torch = Q.frozen(); N = nets(px, a2, torch); x = torch.from_numpy(np.random.default_rng(0).normal(0, 1, (1, 17, 128, 128)).astype('float32'))
    with torch.no_grad(): u = [n(x) for n in N.values()]
    assert len(u) == 9 and all(torch.isfinite(v).all() for v in u) and len({float(v.mean()) for v in u}) == 9; print('nine readers load by md5 and answer noise differently'); r = np.random.default_rng(1); g = np.repeat(np.arange(40), 8)
    for nm, e in (('RALLP_S and R2AR see it', dict(PUB=0, RALLP_S=.6, R2AR=.6)), ('nobody does', dict(PUB=0, RALLP_S=0, R2AR=0))):
        print('--- made-up:', nm); base = {a: r.normal(0, 1, 320) for a in KIND}; table({((q, b), a): np.stack([.7 * base[a] + .7 * r.normal(0, 1, 320) + e[q] * (a != 'NONE_H'), np.zeros(320)], 1) for q in FAM for b in BB for a in KIND}, g)
    print('SELFTEST OK')
if WHAT in ('part', 'read'): L = open(f'{H}/LOCK_STARTS.txt').read().splitlines(); me = S.md5f(os.path.abspath(__file__)); assert any('[the judge] ->' in l and 'LEARNING CHECK' in l for l in L) and any('[the checker' in l and 'LEARNING CHECK YES' in l and 'PASS' in l and me in l for l in L), 'no word'
if WHAT == 'part':
    o = f'{H}/out/STARTS_{I}.npz'; assert I in range(4) and not os.path.exists(o), 'made already'; V, g = score(range(4000 + 10 * I, 4010 + 10 * I)); np.savez(o, g=g, code=me, **{f'{q}|{b}|{a}': np.array(v) for ((q, b), a), v in V.items()}); print('PART DONE', I, len(g), 'pairs')
if WHAT == 'read':
    assert not os.path.exists(f'{H}/out/STARTS.npz'), 'read already'; P = [np.load(f'{H}/out/STARTS_{i}.npz') for i in range(4)]; assert all(str(p['code']) == me and len(p['g']) == 80 for p in P); g = np.concatenate([p['g'] for p in P]); V = {((q, b), a): np.concatenate([p[f'{q}|{b}|{a}'] for p in P]) for q in FAM for b in BB for a in KIND}; np.savez(f'{H}/out/STARTS.npz', g=g, **{f'{q}|{b}|{a}': v for ((q, b), a), v in V.items()}); table(V, g)

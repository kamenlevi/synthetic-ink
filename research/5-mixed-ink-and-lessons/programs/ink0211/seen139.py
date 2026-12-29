"""lab ink0211 seen139.py (the test page). seen139.py run START (1A121 1A122 1B131 1B132) | read | test (stand-in reader on real crops, no real reader, no score read)"""
import os, sys, json, glob, time, resource
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ[v] = '1'
sys.path.insert(0, 'LABS/ink0211/code'); import swap as S, numpy as np, cv2
H = S.H; B = f'{S.LB}/fine/big'; READERS = ('1A121', '1A122', '1B131', '1B132'); QN = 100; qs = np.linspace(.005, .995, QN); LOCK = f'{H}/LOCK_SEEN.txt'
ARMS = ['real', 'near', 'far1', 'far2', 'own', 'own_t', 'flat', 'flat_t', 'smooth', 'smooth_t', 'fine', 'fine_t', 'outer', 'outer_t', 'inner', 'inner_t', 'hole', 'look139', 'look139x3', 'lookP4']; BOX = np.zeros((128, 128), bool); BOX[16:112, 16:112] = True
def letters():
    M = np.load(f'{B}/FM_clearS.npz'); w, pl = M['win'].astype(str), M['place'].astype(str); g = np.random.default_rng(930800); C = json.load(open(f'{S.F}/data/proxy4/SPLIT3.json'))['cells']; J = []
    for p in sorted(set(pl[M['scroll'].astype(str) == 'PHerc0139'])): J += sorted(g.permutation(np.flatnonzero(pl == p))[:6].tolist())
    for i in J: assert w[i] in C['0B']['train'] and w[i] not in C['0B']['test'] and w[i] not in C['1A']['train'] and w[i] not in C['1B']['train']
    return M, np.array(J), w, pl
def crops(A, sd, i, other):
    """A (4, 17, 128, 128) uint8 -> (arms, 17, 128, 128) float32"""
    A = A.astype(np.float32); L, N, F, F2 = A; w = np.interp(sd, (0, 6), (1, 0)).astype(np.float32)[None]; k = sd <= 0; G = lambda a: np.stack([cv2.GaussianBlur(x, (0, 0), 4., borderType=cv2.BORDER_REFLECT_101) for x in a]); mn = lambda a: (a[:, k].mean(1) - N[:, k].mean(1))[:, None, None]; lay = np.arange(17)[:, None, None]
    gL, gN, gF = G(L), G(N), G(F); put = lambda d: N + w * d; o = (lay < 8).astype(np.float32); p = lambda look: S.paint(k, A[1].astype(np.uint8), 930900 + int(i), look).astype(np.float32); p139 = p(other)
    V = [L, N, F, F2, put(L - N), put(F - N), put(mn(L)), put(mn(F)), put(gL - gN), put(gF - gN), put((L - gL) - (N - gN)), put((F - gF) - (N - gN)), put(o * (L - N)), put(o * (F - N)), put((1 - o) * (L - N)), put((1 - o) * (F - N)), L + w * (F - L), p139, N + 3 * (p139 - N), p('P4')]
    V = np.stack(V); V[4:] = np.where((V[1] == 0)[None], 0, V[4:]); V[16] = np.where(L == 0, 0, V[16]); return np.clip(np.rint(V), 0, 255)
def run(start, model=None, n=None):
    if model is None: S_ = open(LOCK).read(); assert '[the judge]' in S_ and '[the checker]' in S_ and S.md5f(os.path.abspath(__file__)) in S_, 'REFUSED: no line on file'
    M, J, W, pl = letters(); J = J if n is None else J[:n]; R2, px, a2, torch = S.Q.frozen(); torch.set_num_threads(1); D = R2.A.Data(f'{S.F}/data/cgen5/pack', 0); sys.path.insert(0, f'{H}/code'); import mklook; half = mklook.halves()[0]; A = np.load(f'{B}/F_clearS.npy', mmap_mode='r'); net = model or S.net(start, px, a2, torch).eval(); R, t0 = [], time.time()
    for i in J:
        X = crops(np.asarray(A[i]), M['sd'][i], i, 'Y' if half[W[i].split('_')[2]] == 'X' else 'X'); m, s = px.norm_stats(D, [W[i]], {})[0]; K = (M['sd'][i] <= 0) & BOX & ~M['bad'][i].astype(bool); o = []
        with torch.no_grad():
            for j in range(0, len(X), 2): u = torch.sigmoid(net(torch.from_numpy((X[j:j + 2] - m) / s).float() if model else torch.from_numpy((X[j:j + 2] - m) / s).float())).numpy().reshape(-1, 128, 128); o += [np.quantile(px.smooth(v)[K], qs) for v in u]
        R.append(o)
    R = np.array(R, np.float32); print(start, len(J), 'letters', f'{time.time() - t0:.0f} s, peak GB', round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2), flush=True)
    if model: return R, pl[J], np.array([W[i].split('_')[2] for i in J])
    np.savez(f'{H}/out/SEEN139_{start}.npz', r=R, idx=J, place=pl[J], seg=np.array([W[i].split('_')[2] for i in J]))
def report(Rs, pl, sg):
    E = []
    for r in Rs: pool = np.sort(r[:, 1:4].ravel()); E.append(((np.searchsorted(pool, r, 'left') + np.searchsorted(pool, r, 'right')) / 2 / len(pool)).mean(-1))
    e = np.mean(E, 0); a = {n: k for k, n in enumerate(ARMS)}; g = np.random.default_rng(930810); WT = []
    for u in (pl, sg): k, ix = np.unique(u, return_inverse=True); WT.append(np.array([np.bincount(g.integers(0, len(k), len(k)), minlength=len(k))[ix] for _ in range(2000)], float))
    ci = lambda v: (float(v.mean()), min(np.quantile(W @ v / W.sum(1), .025) for W in WT), max(np.quantile(W @ v / W.sum(1), .975) for W in WT)); f = lambda q: '%+.3f [%+.3f, %+.3f]' % q; re = e[:, 0] - e[:, 1]; r0, tw = ci(re), ci(e[:, a['own_t']] - e[:, 1]); ok = r0[1] > 0 and -.25 * r0[0] < tw[1] and tw[2] < .25 * r0[0]; out = {}
    print('letters', len(pl), 'places', len(set(pl)), 'segments', len(set(sg)), '| real - near', f(r0), '| own twin - near', f(tw), '| CONTROLS', 'pass' if ok else 'FAIL: NO WORD')
    for n, v in [(n + ' - twin', e[:, a[n]] - e[:, a[n + '_t']]) for n in ('own', 'flat', 'smooth', 'fine', 'outer', 'inner')] + [(n + ' - near', e[:, a[n]] - e[:, 1]) for n in ('hole', 'look139', 'look139x3', 'lookP4')]:
        s = [np.quantile((W @ v) / (W @ re), q) for W in WT for q in (.025, .975)]; m, lo, hi = v.mean() / re.mean(), min(s[0], s[2]), max(s[1], s[3]); w = 'CARRIES IT' if m >= .5 and lo > .25 else "DOESN'T" if hi < .25 else 'UNCLEAR'; out[n] = w if ok else 'NO WORD'; print(f'{n:18s} {f(ci(v))} | share of real {m:.2f} [{lo:.2f}, {hi:.2f}] | {out[n]}')
    print('real - near, per reader:', [round(float((x[:, 0] - x[:, 1]).mean()), 3) for x in E]); return out
def read(): z = [np.load(f'{H}/out/SEEN139_{s}.npz') for s in READERS]; assert all((q['idx'] == z[0]['idx']).all() for q in z); report([q['r'] for q in z], z[0]['place'], z[0]['seg'])
def test():
    """a stand-in reader that sees one thing: (1) mean of layers 0-7, (2) fine detail in layers 8-16; the words must name it. Also: crops outside the patch equal near, twins carry no letter"""
    import torch; C = type('C', (), {'eval': lambda s: s}); blur = lambda x, s: torch.from_numpy(np.stack([np.stack([cv2.GaussianBlur(l, (0, 0), s) for l in v]) for v in x.numpy()]))
    M, J, W, pl = letters(); A = np.load(f'{B}/F_clearS.npy', mmap_mode='r'); print('letters', len(J), 'places', len(set(pl[J])), 'segments', len({W[i].split('_')[2] for i in J}))
    for i in J[:3]: X = crops(np.asarray(A[i]), M['sd'][i], i, 'X'); far = M['sd'][i] > 12; assert (np.abs(X[4:16][:, :, far] - X[1][:, far]).max() == 0) and (np.abs(X[17:][:, :, far] - X[1][:, far]).max() == 0) and (X[12, 8:] == X[1, 8:]).all() and (X[14, :8] == X[1, :8]).all()
    print('patches stay inside 12 px; outer / inner touch only their layers')
    for nm, fn in (('sees brightness at layers 4-7', lambda x: blur(x[:, 4:8].mean(1, keepdim=True), 3.) * 4), ('sees fine detail at layers 8-12', lambda x: blur((x[:, 8:13] - blur(x[:, 8:13], 2.)) ** 2, 4.).mean(1, keepdim=True) * 40)):
        R, p, s = run('stand-in', lambda x, fn=fn: fn(x) - 1., 40); print('-- stand-in', nm); report([R], p, s)
    g = np.random.default_rng(930820); R = g.normal(0, 1, (120, len(ARMS), QN)).astype(np.float32); R += g.normal(0, .3, (120, len(ARMS), 1)); a = ARMS.index; R[:, a('real')] += 2; R[:, a('hole')] += 0; p, s = pl[J], np.array([W[i].split('_')[2] for i in J])
    for nm, add, tw in (('the signal is fine detail, layers 8-16', {'own': 2, 'fine': 1.8, 'inner': 2}, 0), ('the same, but the twin reads low: must give NO WORD', {'own': 2, 'fine': 1.8, 'inner': 2}, -1.), ('the same, but the twin reads high: must give NO WORD', {'own': 2, 'fine': 1.8, 'inner': 2}, 1.)):
        Q_ = R.copy()
        for n, v in add.items(): Q_[:, a(n)] += v
        for n in ARMS:
            if n.endswith('_t'): Q_[:, a(n)] += tw
        print('-- made-up scores:', nm); report([Q_], p, s)
if __name__ == '__main__': {'run': run, 'read': read, 'test': test}[sys.argv[1]](*sys.argv[2:])

""""""
import sys; mode = sys.argv[1]; sys.path.insert(0, 'LABS/match/code'); from base import *; import cpaint as CP, time
SZ = (32, 16, 8); ARMS = ['real', 'near', 'far1', 'far2'] + [f'{k}{b}' for b in SZ for k in ('ink', 'twin')]; c = slice(16, 112); OUT = f'{HERE}/out/QU_%s_%s.npz'; QN = 100; NC = 300
class Lib:
    """donor crops, kept in memory only while needed (a few letters)"""
    def __init__(s, S): s.S, s.m = S, {}
    def __call__(s, j):
        if j not in s.m:
            if len(s.m) > 40: s.m.pop(next(iter(s.m)))
            A = s.S.x(j)[:3].astype(np.float32); K = (s.S.sd[j] <= 2) & (A[1] > 0).all(0); lev = A[1][:, K].mean(1)[:, None, None] if K.sum() > 50 else A[1].mean((1, 2))[:, None, None]; s.m[j] = (A[0] - lev, A[2] - lev, (A[0] > 0).all(0) & (A[2] > 0).all(0))
        return s.m[j]
def fill(S, lib, i, b, g):
    """-> (ink, twin) fields (17, 128, 128) relative to the bare level, for outline i, and the donors used"""
    sd = S.sd[i]; use = sd < 6; ys, xs = np.nonzero(use); oy, ox = g.integers(0, b, 2); D = [j for j in range(S.n) if S.place[j] != S.place[i]]; T = np.clip(sd, -8, 6); num = np.zeros((2, 17, 128, 128), np.float32); den = np.zeros((128, 128), np.float32); used = []; m = 2
    r = np.minimum(np.arange(b + 2 * m) + 1, np.arange(b + 2 * m)[::-1] + 1).clip(0, 2 * m) / (2 * m); wt = (r[:, None] * r[None]).astype(np.float32) ** 2
    for y in range(ys.min() - ys.min() % b - oy, ys.max() + 1, b):
        for x in range(xs.min() - xs.min() % b - ox, xs.max() + 1, b):
            y0, x0, y1, x1 = max(y - m, 0), max(x - m, 0), min(y + b + m, 128), min(x + b + m, 128)
            if y1 <= y0 or x1 <= x0 or not use[y0:y1, x0:x1].any(): continue
            h, w = y1 - y0, x1 - x0; t = T[y0:y1, x0:x1]; k = use[y0:y1, x0:x1]; J = g.choice(D, 30); best = []
            for j in J:
                P = np.clip(S.sd[j], -8, 6)
                for _ in range(NC // 30): yy, xx = g.integers(8, 121 - h), g.integers(8, 121 - w); best.append((float(np.abs(P[yy:yy + h, xx:xx + w] - t)[k].mean()), int(j), int(yy), int(xx)))
            for e, j, yy, xx in sorted(best)[:20]:
                L, F, ok = lib(j)
                if ok[yy:yy + h, xx:xx + w].all(): break
            else: continue
            q = wt[y0 - y + m:y0 - y + m + h, x0 - x + m:x0 - x + m + w]; num[0, :, y0:y1, x0:x1] += q * L[:, yy:yy + h, xx:xx + w]; num[1, :, y0:y1, x0:x1] += q * F[:, yy:yy + h, xx:xx + w]; den[y0:y1, x0:x1] += q; used.append((j, e))
    return num / np.maximum(den, 1e-6), den > 0, used
def crops(S, lib, i):
    A = S.x(i).astype(np.float32); H = A[1]; sd = S.sd[i]; w = np.interp(sd, (0, 6), (1, 0)).astype(np.float32); K = (sd <= 2) & (H > 0).all(0); lev = H[:, K].mean(1)[:, None, None]; V = [*A]; info = []
    for b in SZ:
        o, d, u = fill(S, lib, i, b, np.random.default_rng([909000, int(i), b])); ww = w * d; info.append((d[sd <= 0].mean(), np.mean([e for _, e in u]), len({j for j, _ in u}))); V += [H + ww * (lev + o[q] - H) for q in (0, 1)]
    V = np.stack(V); V[4:] = np.where(H[None] == 0, 0, V[4:]); return np.clip(np.rint(V), 0, 255), np.array(info)
def order(S):
    Z = np.load(f'{C2.OUT}/FM_B.npz'); st = dict(zip(Z['win'].astype(str), Z['st'])); return np.random.default_rng(900080).permutation([i for i in range(S.n) if S.win[i] in st])[120:200], st
def run(seed, ch, model=None):
    import torch, proof as P; torch.set_num_threads(1); t0 = time.time(); m, px = (model, None) if model else P.reader(seed); S = Side('B'); J, st = order(S); J = J[40 * ch:40 * ch + 40] if model is None else J[:3]; lib = Lib(S); R, IN = [], []; qs = np.linspace(.005, .995, QN)
    for i in J:
        V, info = crops(S, lib, i); a, b = st[S.win[i]]; V = V[:, :, c, c].astype(np.float32); K = ((S.sd[i] <= 0) & BOX)[c, c]; o = []
        with torch.no_grad():
            for j in range(0, len(V), 2): p = torch.sigmoid(m((torch.from_numpy(V[j:j + 2]) - float(a)) / float(b))).numpy(); o += [(u if model else px.smooth(u)).astype(np.float32) for u in p]
        R.append([np.quantile(p[K], qs) for p in o]); IN.append(info)
    if model: return np.array(R)
    import resource; np.savez(OUT % (seed, ch), r=np.array(R, np.float32), info=np.array(IN), idx=J, place=S.place[J]); print(seed, ch, len(J), f'{time.time() - t0:.0f} s, peak GB', round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2))
def rank(r, pool): return (np.searchsorted(pool, r, 'left') + np.searchsorted(pool, r, 'right')).mean(-1) / 2 / len(pool)
def report(E, pl):
    from read_clear import Boot
    B = Boot(pl); a = {n: k for k, n in enumerate(ARMS)}; e = E.mean(0); f = lambda v: '%+.3f [%+.3f, %+.3f]' % B(v)[:3]; real = e[:, 0] - e[:, 1]; r0 = B(real); print('letters', len(pl), 'places', len(set(pl)), '| real - near', f(real)); out = []
    for b in SZ:
        t = e[:, a[f'twin{b}']] - e[:, 1]; v = e[:, a[f'ink{b}']] - e[:, a[f'twin{b}']]; s = (B.W @ v) / (B.W @ real); m = v.mean() / real.mean(); lo, hi = np.quantile(s, (.025, .975)); ok = r0[1] > 0 and -.25 * r0[0] < B(t)[1] and B(t)[2] < .25 * r0[0]; w = 'NO WORD (control)' if not ok else 'SEEN' if m >= .5 and lo > .25 else 'NOT SEEN' if hi < .25 else 'UNCLEAR'; out.append(w); print(f'blocks of {b} px: twin - near', f(t), '| ink - twin', f(v), f'| share of real {m:.2f} [{lo:.2f}, {hi:.2f}] | {w}')
    print('each arm - near, per reader:'); [print(f'  {n:7s}', ' '.join('%+.3f' % (E[s][:, j] - E[s][:, 1]).mean() for s in range(len(E)))) for n, j in a.items() if n != 'near']; return out
def read():
    E = []
    for s in (511, 512, 513):
        f = [OUT % (s, k) for k in (0, 1)]; all(os.path.exists(g) for g in f) or sys.exit(f'reader {s}: pieces missing'); p = [np.load(g) for g in f]; r = np.concatenate([g['r'] for g in p]); len(r) == 80 or sys.exit('not 80 letters'); pl = np.concatenate([g['place'] for g in p]); E.append(rank(r, np.sort(r[:, 1:4].ravel())))
    report(np.array(E), pl); q = np.concatenate([g['info'] for g in p]); [print(f'blocks of {b} px: outline filled {q[:, k, 0].mean():.3f}, mean miss in edge distance {q[:, k, 1].mean():.2f} px, donors a letter {q[:, k, 2].mean():.1f}') for k, b in enumerate(SZ)]
def test():
    S = Side('B'); lib = Lib(S); J, _ = order(S); ok = []; F = {n: [] for n in ARMS}; IN = []
    for i in J[:12]:
        V, info = crops(S, lib, i); sd = S.sd[i]; H = V[1]; IN.append(info); ok += [not (V[4:] != H)[:, :, sd >= 6].any(), not V[4:][:, H == 0].any(), np.array_equal(V[:4], S.x(i))]; k = core(sd)
        for n, v in zip(ARMS, V): x = np.moveaxis(v, 0, -1).astype(np.float32); F[n].append(.5 * np.log(((x - CP.G(x, 2.))[k] ** 2).mean(0))[8:13].mean())
    _, _, u = fill(S, lib, J[0], 16, np.random.default_rng(1)); ok.append(all(S.place[j] != S.place[J[0]] for j, _ in u)); print('PASS' if all(ok) else 'FAIL', 'nothing changes from 6 px outside, empty px stay empty, no donor from the same place', len(ok)); IN = np.array(IN); print('filled / miss px / donors:', {b: IN[:, k].mean(0).round(2).tolist() for k, b in enumerate(SZ)}); print('fine detail layers 8-12 against near, 12 letters:', {n: round(float(np.mean(F[n]) - np.mean(F['near'])), 3) for n in ARMS})
    print('PASS' if run(0, 0, lambda x: x[:, 9]).shape == (3, len(ARMS), QN) else 'FAIL', 'stand-in reader runs'); g = np.random.default_rng(1); pl = g.integers(0, 40, 80).astype(str); X = g.normal(.5, .05, (3, 80, len(ARMS))); 
    for n, v in dict(real=.45, ink32=.4, ink16=.05, ink8=.3, twin8=.25).items(): X[:, :, ARMS.index(n)] += v
    print('PASS' if report(X, pl) == ['SEEN', 'NOT SEEN', 'NO WORD (control)'] else 'FAIL', 'planted answers come back')
if __name__ == '__main__': dict(read=read, test=test)[mode]() if mode in ('read', 'test') else run(int(sys.argv[2]), int(sys.argv[3]))

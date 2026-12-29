""""""
import sys; mode = sys.argv[1]; sys.path.insert(0, 'LABS/match/code'); from base import *; import cpaint as CP, time, inkquilt as Q
SZ = ('0139', 'P4'); BANK = {'0139': (f'{HERE}/BANK_0139_32.npz', '00061462d5efa427303f8b1b98103009'), 'P4': (f'{HERE}/BANK_B_32.npz', '579b97f835df2d3025d18dcca080490c')}; ARMS = ['real', 'near', 'far1', 'far2'] + [f'{k}{b}' for b in SZ for k in ('ink', 'twin')]; c = slice(16, 112); OUT = f'{HERE}/out/QW_%s_%s.npz'; QN = 100; NC = 300
class Lib:
    def __init__(s, S): pass
def crops(S, lib, i):
    A = S.x(i); K = S.sd[i] <= 0; w = (S.sd[i] < 11) * 1.; H = A[1].astype(np.float32); V = np.stack([*A.astype(np.float32), *(H + f(A[1], K, w, 8, 1., 909000 + int(i), *BANK[b], not_place=S.place[i]) for b in SZ for f in (Q.paint, Q.bare))]); return np.clip(np.rint(V), 0, 255), np.array([(1., 0., 0.)])
def order(S):
    Z = np.load(f'{C2.OUT}/FM_B.npz'); st = dict(zip(Z['win'].astype(str), Z['st'])); return np.random.default_rng(900080).permutation([i for i in range(S.n) if S.win[i] in st])[200:280], st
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
        t = e[:, a[f'twin{b}']] - e[:, 1]; v = e[:, a[f'ink{b}']] - e[:, a[f'twin{b}']]; s = (B.W @ v) / (B.W @ real); m = v.mean() / real.mean(); lo, hi = np.quantile(s, (.025, .975)); ok = r0[1] > 0 and -.25 * r0[0] < B(t)[1] and B(t)[2] < .25 * r0[0]; w = 'NO WORD (control)' if not ok else 'SEEN' if m >= .5 and lo > .25 else 'NOT SEEN' if hi < .25 else 'UNCLEAR'; out.append(w); print(f'bank {b}, 32 px: twin - near', f(t), '| ink - twin', f(v), f'| share of real {m:.2f} [{lo:.2f}, {hi:.2f}] | {w}')
    print('each arm - near, per reader:'); [print(f'  {n:7s}', ' '.join('%+.3f' % (E[s][:, j] - E[s][:, 1]).mean() for s in range(len(E)))) for n, j in a.items() if n != 'near']; return out
def read():
    E = []
    for s in (511, 512, 513):
        f = [OUT % (s, k) for k in (0, 1)]; all(os.path.exists(g) for g in f) or sys.exit(f'reader {s}: pieces missing'); p = [np.load(g) for g in f]; r = np.concatenate([g['r'] for g in p]); len(r) == 80 or sys.exit('not 80 letters'); pl = np.concatenate([g['place'] for g in p]); E.append(rank(r, np.sort(r[:, 1:4].ravel())))
    report(np.array(E), pl)
def test():
    S = Side('B'); lib = Lib(S); J, _ = order(S); ok = []; F = {n: [] for n in ARMS}; IN = []
    for i in J[:12]:
        V, info = crops(S, lib, i); sd = S.sd[i]; H = V[1]; IN.append(info); ok += [not (V[4:] != H)[:, :, sd >= 6].any(), not V[4:][:, H == 0].any(), np.array_equal(V[:4], S.x(i))]; k = core(sd)
        for n, v in zip(ARMS, V): x = np.moveaxis(v, 0, -1).astype(np.float32); F[n].append(.5 * np.log(((x - CP.G(x, 2.))[k] ** 2).mean(0))[8:13].mean())
    print('PASS' if all(ok) else 'FAIL', 'nothing changes from 6 px outside, empty px stay empty, (donor places are checked in test_quilt.py)', len(ok)); print('fine detail layers 8-12 against near, 12 letters:', {n: round(float(np.mean(F[n]) - np.mean(F['near'])), 3) for n in ARMS})
    print('PASS' if run(0, 0, lambda x: x[:, 9]).shape == (3, len(ARMS), QN) else 'FAIL', 'stand-in reader runs'); g = np.random.default_rng(1); pl = g.integers(0, 40, 80).astype(str); X = g.normal(.5, .05, (3, 80, len(ARMS))); 
    for n, v in dict(real=.45, ink0139=.05, inkP4=.4).items(): X[:, :, ARMS.index(n)] += v
    ok1 = report(X, pl) == ['NOT SEEN', 'SEEN']; X[:, :, ARMS.index('twin0139')] -= .25; ok1 &= report(X, pl) == ['NO WORD (control)', 'SEEN']
    print('PASS' if ok1 else 'FAIL', 'planted answers come back')
if __name__ == '__main__': dict(read=read, test=test)[mode]() if mode in ('read', 'test') else run(int(sys.argv[2]), int(sys.argv[3]))

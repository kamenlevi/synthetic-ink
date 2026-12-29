"""make.py (lab dress): crops for the three doors. HOST 0139 (OWNINK's sides: their ground, their bank for bare patches), DONOR 0841 (learn: segment PLACE, judge: the other two; no stroke on both sides).
  make.py SIDE WAY N SEED      WAY raw | grey | full (donor's strokes dressed so), laid by OWNINK's own maker, version 0, unchanged -> T9 DRESS/crops/SIDE_{ink,twin,ground}_WAY_SEED.npy, _m.npz
The host's numbers come from bare patches (no stroke) of the host's ground, bank and real windows of the same side (mkstats.py). OWNINK's moved real strokes (v0_38_1) are the other half of every comparison."""
import sys, time, os, json, resource; sys.path.insert(0, '.'); import dress as D, own as O, maker as M, numpy as np
T9 = 'DISK/Prizes/DRESS/crops'; BAD = (26, 27, 29, 30, 31, 34)
def donors(side): N = json.load(open(f'{O.A}/new0841a/names.json')); return [('new0841a', i) for i in range(len(N)) if (N[i]['seg'] == 'PLACE') == (side == 'learn') and i not in BAD]
def side(s, way, seed, most=9):
    S = M.Side(json.load(open(f'{O.H}/sides.json'))[s], 1, seed); r = np.random.default_rng([seed, 41]); d, h = (dict(np.load(f'out/ST_{q}.npz')) for q in (f'0841_{s}', f'0139_{s}')); dr = D.Dresser(d, h, way); w = donors(s); S.bank, P = [], []
    for k in r.permutation(len(w))[:most]:
        a = O.Win(*w[k]); q = D.Dressed(a, dr); ps = [p for p in O.pieces(a) if p.n <= 10000]; q.lab = a.lab
        for p in ps: p.w = q
        S.bank.append(q); P += ps
    S.P = P; S.all = len(P); S.n = np.array([p.n for p in P], float); S.cum = np.cumsum(S.n) / S.n.sum(); return S
if __name__ == '__main__':
    s, way, n, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); t = time.time(); os.makedirs(T9, exist_ok=True); S = side(s, way, seed); print('dressed', f'{time.time() - t:.0f} s,', len(S.P), 'strokes', flush=True); X = {k: np.zeros((n, 17, 128, 128), np.uint8) for k in ('ink', 'twin', 'ground')}; E = []; K = []; R = []; o = dict(w='soft', tries=300, best=3)
    for i in range(n):
        q = M.make(S, o, i, seed)
        for k in X: X[k][i] = q[k]
        a = q['a']; E.append(np.where(a >= 1, 2, np.where(a > 0, 3, 0))); K.append(q['K']); R.append(q['rec'])
    f = f'{T9}/{s}_%s_{way}_{seed}'
    for k, v in X.items(): np.save(f % k + '.npy', v)
    np.savez_compressed(f % 'm' + '.npz', e=np.array(E, np.uint8), K=np.array(K), rec=np.array(R)); print(s, way, n, 'pairs', len({q[0] for q in R}), 'strokes used', f'{time.time() - t:.0f} s, peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30:.2f} GB MADE', flush=True)

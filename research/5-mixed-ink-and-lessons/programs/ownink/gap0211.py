"""gap0211.py ROLL STROKEWINS GROUNDWINS: is the bare papyrus right beside the strokes (4 to 28 px) of the same kind as the ground they are moved to? grain (log strength of waves 1.5-3 px and 3-6 px; layers 0-4, 5-10, 11-16) and grey by layer. One row a stroke, one a ground crop of 128 px. Numbers only, no net, no map."""
import sys, json, numpy as np, own as O; from own import T, W, quarter, edt
def clear(w): return edt(np.pad(w.open, 1, constant_values=True))[1:-1, 1:-1] > 10          # away from closed px: their edge would count as grain
def rows(w, m):          # m (H, W) bool -> 6 grain + 17 grey
    q = quarter(m).mean((1, 3)); return np.concatenate([(w.grain * q).sum((1, 2)) / q.sum(), (w.low * q).sum((1, 2)) / q.sum()])
def strokes(L, least=600):
    R = []
    for p, i in L:
        w = O.Win(p, i); P = [q for q in O.pieces(w) if q.n >= least]; ok = clear(w)
        for q in P:
            d = edt(w.lab != q.k); b = w.bare & ok
            for far in (28, 60, 100):          # 0211's packs call nothing bare close to a stroke
                m = b & (d > 4) & (d <= far)
                if m.sum() > 1000: R.append(np.r_[rows(w, m), far]); break
            else: print('no bare papyrus within 100 px:', p.split('/')[-1], i, q.k, int(d[w.bare].min()) if w.bare.any() else None)
    R = np.array(R); print('ring used, px: strokes', {int(k): int((R[:, -1] == k).sum()) for k in np.unique(R[:, -1])}); return R[:, :-1]
def ground(L, n, seed=1):
    r = np.random.default_rng(seed); R = []; per = -(-n // len(L))
    for p, i in L:
        w = O.Win(p, i); k = 0; ok = clear(w) & w.bare
        for _ in range(40 * per):
            y, x = (int(v) * 4 for v in r.integers(0, (W - T) // 4 + 1, 2))
            if w.tiles and max(y % w.tiles, x % w.tiles) > w.tiles - T: continue
            m = np.zeros((W, W), bool); m[y:y + T, x:x + T] = ok[y:y + T, x:x + T]
            if m.sum() < .5 * T * T: continue
            R.append(rows(w, m)); k += 1
            if k >= per: break
        w.g_ = None
    return np.array(R)
def say(name, S, G):
    e = lambda a: a.std(0) / len(a) ** .5; g = S.mean(0) - G.mean(0); u = 2 * np.hypot(e(S), e(G)); sd = G.std(0); f = lambda v, s=1: ' '.join(f'{x:+.{s}f}' for x in v)
    print(f'{name}: {len(S)} strokes, {len(G)} ground crops\n  grain, stroke collar less ground, log units: {f(g[:6], 2)}  (two errors {f(u[:6], 2)}); in spreads of the ground: {f((g / sd)[:6], 2)}\n  grey by layer: {f(g[6:])}\n     two errors: {f(u[6:])}', flush=True); json.dump(dict(name=name, strokes=len(S), ground=len(G), gap=g.tolist(), two_errors=u.tolist(), spread=sd.tolist()), open(f'{O.H}/out/gap_{name}.json', 'w'))
if __name__ == '__main__':
    if sys.argv[1] == '0139': J = json.load(open(f'{O.H}/sides.json')); say('0139_learn', strokes(J['learn']['bank'][:25]), ground(J['learn']['ground'], 200)); say('0139_judge', strokes(J['judge']['bank'][:25]), ground(J['judge']['ground'], 200))
    else:
        C, G = sys.argv[2].split(','), sys.argv[3]; L = [(c, i) for c in C for i in range(len(np.load(f'{c}/b0.npy', mmap_mode='r')))]; n = len(np.load(f'{G}/b0.npy', mmap_mode='r')); S = strokes(L); g = ground([(G, i) for i in range(n)], 300); say(sys.argv[1], S, g)
        for c in C: say(sys.argv[1] + '_' + c.rstrip('/').split('/')[-1], strokes([q for q in L if q[0] == c]), g)

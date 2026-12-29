"""second.py (lab mark, the test page): does the surface under real ink follow its fibres less on a SECOND scroll, PHerc 0009B? No net. Ruler of level.py unchanged (weights from 0139's bare papyrus).
  second.py rows     fresh windows only -> SECOND_0009B.npz (also a half levelled and a wholly levelled plant on the first bare field of every stroke)
  second.py plants   bare papyrus only: can the ruler see anything here?
  second.py word     the count"""
import sys, json, time, level as V, relief as L, twins as W, dose5 as D5, numpy as np; H, N, A = W.H, W.N, W.A; PK = 'new0009b'; F_ = f'{H}/SECOND_0009B.npz'; S2 = (4, 5); COV = .6
over = lambda a, b: a['seg'] == b['seg'] and abs(a['y0'] - b['y0']) < 1024 and abs(a['x0'] - b['x0']) < 1024
def rows():
    t = time.time(); n = json.load(open(f'{A}/{PK}/names.json')); v = np.load(f'{A}/{PK}/v.npy', mmap_mode='r'); lab = np.load(f'{W.L}/{PK}_b.npy', mmap_mode='r'); seen = [n[int(w.split('|')[1])] for w in np.unique(np.load(f'{H}/LEVEL_{PK}_new.npz')['who'])]; I, B, Q, G, Z, D = [], [], [], [], [], []; why = dict(seen=0, bare=0, face=0); e = np.arange(0, 897, 8); aa, cc = np.meshgrid(e, e, indexing='ij'); box = lambda C, q: C[aa + N - q, cc + N - q] - C[aa + q, cc + N - q] - C[aa + N - q, cc + q] + C[aa + q, cc + q]
    for w, nm in enumerate(n):
        if any(over(nm, s) for s in seen): why['seen'] += 1; continue
        b = np.asarray(lab[w]); I0, I1 = (np.pad((b == q).astype(np.int64), ((1, 0), (1, 0))).cumsum(0).cumsum(1) for q in (0, 1)); ink = box(I1, 16); ok1 = (ink > 1500) & (ink < 6000) & (box(I0, 16) + ink > .65 * 96 * 96); ok0 = (box(I0, 8) > .8 * (N - 16) ** 2) & (box(I1, 8) == 0); fa, fc = aa[ok0], cc[ok0]
        if not ok1.any() or len(fa) < 2: why['bare'] += 1; continue
        V0 = np.asarray(v[w][:16]); p = np.random.default_rng(w).permutation(np.argwhere(ok1) * 8); done = []; tries = 0
        for y, x in p.tolist():
            if len(done) == 2 or tries == 8: break
            if any(max(abs(y - a), abs(x - c)) < 96 for a, c in done): continue
            tries += 1; bb = b[y:y + N, x:x + N]; mk = bb == 1; mk[:16] = mk[112:] = False; mk[:, :16] = mk[:, 112:] = False; q = V0[:, y:y + N, x:x + N]; ci = W.face(q)[1][mk].mean()
            if ci < COV or (q[:, mk] == 0).mean() > .002: why['face'] += 1; continue
            f = []
            for a, d in sorted(zip(fa.tolist(), fc.tolist()), key=lambda z: np.hypot(z[0] - y, z[1] - x))[:20]:
                if any(np.hypot(a - z[0], d - z[1]) < 48 for z in f) or (b[a:a + N, d:d + N][mk] != 0).mean() > .01: continue
                g = V0[:, a:a + N, d:d + N]
                if (g[:, mk] == 0).mean() > .002: continue
                cb = W.face(g)[1][mk].mean()
                if cb < COV: continue
                f.append((a, d, V.table(g, mk)[0], g, cb))
                if len(f) == 2: break
            if len(f) < 2: why['bare'] += 1; continue
            T = V.table(q, mk, bb == 0)[0]; g = f[0][3]; ff, k = W.face(g); o = D5.fine(L.ground(ff, k, np.ones((N, N), bool))[1]); s = lambda z: np.rint(L.slid(g, (z * o).astype(np.float32))).astype(np.uint8); I.append(T); B.append([z[2] for z in f]); Q.append([V.table(s(z), mk)[0] for z in (-.5, -1.)]); G.append(w); Z.append(nm['seg']); D.append((np.median(W.face(q)[0][mk]), np.median(ff[mk]), ci, (f[0][4] + f[1][4]) / 2)); done.append((y, x))
    np.savez(F_ + '.tmp.npz', I=np.array(I), B=np.array(B), P=np.array(Q), who=np.array(G), seg=np.array(Z), face=np.array(D)); W.os.replace(F_ + '.tmp.npz', F_); print('0009B', len(I), 'strokes in', len(set(G)), 'windows,', len(set(Z)), 'segments; left out', why, f'{time.time() - t:.0f} s')
def ratio(top, bot, unit, seed):
    """slope of top over slope of bot; range by drawing whole units"""
    w = V.weights(np.load(f'{H}/LEVEL_fields.npz')['X'][:, 0], S2); f = lambda T: [np.mean(z, 0) for z in zip(*[V.follow(T[:, k], w, S2) for k in range(T.shape[1])])]; u, ui = np.unique(unit, return_inverse=True); a, b, c, d = (np.bincount(ui, z, len(u)) for z in f(top) + f(bot)); F = lambda q: (a[q].sum(-1) / b[q].sum(-1)) / (c[q].sum(-1) / d[q].sum(-1)); r = np.random.default_rng(seed).integers(0, len(u), (4000, len(u))); al = np.arange(len(u)); return float(F(al)), *map(float, np.percentile(F(r), (2.5, 97.5))), [float(F(al[al != i])) for i in al], float(c.sum() / d.sum())
def plants(q=None):
    q = q or np.load(F_); o = {}
    for k, t, b in (('half', q['P'][:, :1], q['B'][:, :1]), ('whole', q['P'][:, 1:], q['B'][:, :1]), ('bare', q['B'][:, :1], q['B'][:, 1:])): x, y = ratio(t, b, q['who'], 3), ratio(t, b, q['seg'], 4); o[k] = (x[0], min(x[1], y[1]), max(x[2], y[2])); print('  %-28s %.2f [%.2f, %.2f] by windows, [%.2f, %.2f] by segments; own slope of bare papyrus %.2f' % (dict(half='half levelled bare papyrus', whole='wholly levelled', bare='bare against bare')[k], *x[:3], *y[1:3], x[4]))
    return o
def word():
    q = np.load(F_); o = plants(q); x, y = ratio(q['I'][:, None], q['B'], q['who'], 5), ratio(q['I'][:, None], q['B'], q['seg'], 6); lo, hi = min(x[1], y[1]), max(x[2], y[2]); print('  UNDER REAL INK %.2f [%.2f, %.2f] by windows, [%.2f, %.2f] by segments; without any one segment %.2f to %.2f; face, middle layer: ink %.1f, bare %.1f; face found, share of px: ink %.2f, bare %.2f' % (*x[:3], *y[1:3], min(y[3]), max(y[3]), *np.median(q['face'], 0))); up = q['face'][:, 0] <= 12.5
    for t, m in (('face at layer 12.5 or below that number', up), ('face above layer 12.5', ~up)):
        if m.sum() > 9: print('    print only, %s: %d strokes, %.2f' % (t, m.sum(), ratio(q['I'][m][:, None], q['B'][m], q['who'][m], 7)[0]))
    print('  WORD:', 'NO WORD: bare against bare is off 1' if not o['bare'][1] < 1 < o['bare'][2] else 'BLIND: a half levelled plant is not seen here' if o['half'][2] >= 1 else 'IT HOLDS ON A SECOND SCROLL' if hi < 1 and max(y[3]) < 1 else 'IT DOES NOT HOLD ON 0009B (less than about a fifth)' if lo > .88 else 'NOT KNOWN')
if __name__ == '__main__': dict(rows=rows, plants=plants, word=word)[sys.argv[1]]()

"""level.py (lab mark, the test page): is the surface under real ink LEVELLED? How far does the fine height still follow the fibres beneath: 1 = as bare papyrus, 0 = level. No net.
  level.py plants                 weights from look's bare fields; levelled, half levelled, rougher, stranger's height, noise must come out right
  level.py rows PACK [new|old]    strokes of open packs and the same outlines on bare papyrus of the SAME window -> LEVEL_<pack>_<which>.npz (new = windings never counted here; old = look and say)
  level.py word                   the count of the test page"""
import sys, json, time, os, glob, relief as L, twins as W, dose5 as D5, numpy as np, cv2; H, N, K, A = W.H, W.N, W.K, W.A; edt = W.edt; whole = np.ones((N, N), bool); SETS = (('MAIN: greys 2 and 3 px inside', (4, 5)), ('1 to 3 px inside', (3, 4, 5)), ('all six depths', (0, 1, 2, 3, 4, 5)))
def table(V, m, bare=whole):
    """[bins, 7, 7] products of six depths' fine greys and the fine height (last), inside the outline less 2 px"""
    f, ok = W.face(V); h = L.ground(f, ok, bare)[1]; return W.spectrum(np.concatenate([W.split(W.sheet(V, f))[1], D5.fine(h)[None] * 20]), W.soft(edt(m) > 2)), ok
def follow(C, w, S):
    """C [n, bins, 7, 7] -> (height that goes with the forecast, forecast's own strength), a row a stroke; their ratio is the slope"""
    s = np.array(S); return np.einsum('bi,nbi->n', w, C[:, :, s, 6]), np.einsum('bi,nbij,bj->n', w, C[:, :, s][:, :, :, s], w)
def weights(C, S): s = np.array(S); Q = C.mean(0); return np.stack([np.linalg.solve(Q[b][np.ix_(s, s)] + 1e-3 * np.trace(Q[b][np.ix_(s, s)]) * np.eye(len(s)), Q[b][s, 6]) for b in range(W.NB)])
KIND = ('own', 'levelled', 'half', 'rougher', 'stranger', 'noise')
def plants():
    X = []; O = [z[0] for z in np.load(f'{H}/CUT_relief_look.npz')['M']]; D = [d[k] for d in L.full('look') for k in ('tar', 'bar')]; g = [L.ground(d['f'], d['ok'], whole)[1] for d in D]
    for i, d in enumerate(D):
        o = D5.fine(g[i]); e = g[(i + 11) % len(D)]; r = np.random.default_rng(i).standard_normal((N, N)); q = np.fft.irfft2(np.abs(np.fft.rfft2(D5.fine(e))) * np.exp(1j * np.angle(np.fft.rfft2(r))), s=(N, N)); r8 = lambda x: np.rint(x).astype(np.uint8); S = lambda x: r8(L.slid(d['V'], x.astype(np.float32))); X.append([table(V, O[i // 2])[0] for V in (d['V'], S(-o), S(-.5 * o), S(.5 * o), S(e - g[i]), S(q - o))])
    X = np.array(X); np.savez(f'{H}/LEVEL_fields.npz', X=X); g2 = (np.arange(len(X)) // 2) % 2; r = np.random.default_rng(1).integers(0, len(X), (4000, len(X)))
    for t, S in SETS:
        a, b = np.zeros((6, len(X))), np.zeros((6, len(X)))
        for h in (0, 1):
            w = weights(X[g2 != h, 0], S)
            for k in range(6): a[k, g2 == h], b[k, g2 == h] = follow(X[g2 == h, k], w, S)
        F = lambda k, q=None: (a[k].mean() / b[k].mean()) if q is None else a[k][q].mean(1) / b[k][q].mean(1); print(t, '| slope of own height %.2f;' % F(0), 'against it:', ', '.join('%s %.2f [%.2f, %.2f]' % (KIND[k], F(k) / F(0), *np.percentile(F(k, r) / F(0, r), (2.5, 97.5))) for k in range(1, 6)))
def rows(p, which='new'):
    t = time.time(); S = json.load(open(f'{H}/SEGS139.json')) if p.startswith('y139') else {}; names = json.load(open(f'{A}/{p}/names.json')); v = np.load(f'{A}/{p}/v.npy', mmap_mode='r'); lab = np.load(f'{W.L}/{p}_b.npy', mmap_mode='r'); wind = lambda s: int(S[s].split('-w')[1][:3]) if '-w' in S.get(s, '') else 0; I, B, G, Z = [], [], [], []; used = set(W.LOOK + W.SAY); why = dict(size=0, bare=0, face=0); e = np.arange(0, 897, 8); aa, cc = np.meshgrid(e, e, indexing='ij'); box = lambda Q, q: Q[aa + N - q, cc + N - q] - Q[aa + q, cc + N - q] - Q[aa + N - q, cc + q] + Q[aa + q, cc + q]
    for w, nm in enumerate(names):
        n = wind(nm['seg'])
        if p.startswith('y139') and (n in used) != (which == 'old'): continue
        b = np.asarray(lab[w]); k, c, st, _ = cv2.connectedComponentsWithStats((b == 1).astype(np.uint8), connectivity=8); good = [j for j in range(1, k) if 1000 < st[j, 4] < 7000 and st[j, 2] <= 96 and st[j, 3] <= 96]; why['size'] += k - 1 - len(good)
        if not good: continue
        V = np.asarray(v[w][:16]); I0, I1 = (np.pad((b == q).astype(np.int64), ((1, 0), (1, 0))).cumsum(0).cumsum(1) for q in (0, 1)); ok0 = (box(I0, 8) > .8 * (N - 16) ** 2) & (box(I1, 8) == 0); fa, fc = aa[ok0], cc[ok0]; got = 0
        for j in np.random.default_rng(w).permutation(good):
            y, x = (int(np.clip(st[j, a] + st[j, s] // 2 - N // 2, 0, 1024 - N)) for a, s in ((1, 3), (0, 2))); mk = c[y:y + N, x:x + N] == j; q = V[:, y:y + N, x:x + N]; mk[:16] = mk[112:] = False; mk[:, :16] = mk[:, 112:] = False
            if mk.sum() < 1000: continue
            T, ok = table(q, mk, b[y:y + N, x:x + N] == 0)
            if ok[mk].mean() < .85 or (q[:, mk] == 0).mean() > .002: why['face'] += 1; continue
            f = []
            for a, d in sorted(zip(fa.tolist(), fc.tolist()), key=lambda z: np.hypot(z[0] - y, z[1] - x))[:60]:
                if any(np.hypot(a - z[0], d - z[1]) < 48 for z in f) or (b[a:a + N, d:d + N][mk] != 0).mean() > .01: continue
                q = V[:, a:a + N, d:d + N]
                if (q[:, mk] == 0).mean() > .002: continue
                T2, ok = table(q, mk)
                if ok[mk].mean() < .85: continue
                f.append((a, d, T2))
                if len(f) == 2: break
            if len(f) < 2: why['bare'] += 1; continue
            I.append(T); B.append([z[2] for z in f]); G.append(f'{p}|{w}'); Z.append(n); got += 1
            if got == 3: break
    np.savez(f'{H}/LEVEL_{p}_{which}.npz', I=np.array(I), B=np.array(B), who=np.array(G), wind=np.array(Z)); print(p, which, len(I), 'strokes in', len(set(G)), 'windows, windings', sorted(set(Z)), 'left out', why, f'{time.time() - t:.0f} s')
def word(tag='y139*_new'):
    X = np.load(f'{H}/LEVEL_fields.npz')['X'][:, 0]; Q = [np.load(f) for f in sorted(glob.glob(f'{H}/LEVEL_{tag}.npz'))]; Q = [q for q in Q if len(q['I'])]; I, B, who, wind = (np.concatenate([q[k] for q in Q]) for k in ('I', 'B', 'who', 'wind')); u, ui = np.unique(who, return_inverse=True); r = np.random.default_rng(2).integers(0, len(u), (4000, len(u))); print(f'{tag}: {len(I)} strokes, {len(u)} windows, windings', {int(z): int((wind == z).sum()) for z in np.unique(wind)}); out = None
    for t, S in SETS:
        w = weights(X, S); a, b = follow(I, w, S); c, d = (sum(z) / 2 for z in zip(*(follow(B[:, k], w, S) for k in (0, 1)))); c0, d0 = follow(B[:, 0], w, S); c1, d1 = follow(B[:, 1], w, S); s = lambda x: np.bincount(ui, x, len(u)); sa, sb, sc, sd, s0, t0, s1, t1 = map(s, (a, b, c, d, c0, d0, c1, d1)); F = lambda q: (sa[q].sum(-1) / sb[q].sum(-1)) / (sc[q].sum(-1) / sd[q].sum(-1)); al = np.arange(len(u)); lo, hi = np.percentile(F(r), (2.5, 97.5)); nn = lambda q: (s0[q].sum(-1) / t0[q].sum(-1)) / (s1[q].sum(-1) / t1[q].sum(-1)); each = [(a[wind != z].sum() / b[wind != z].sum()) / (c[wind != z].sum() / d[wind != z].sum()) for z in np.unique(wind)]
        print('  %-32s ink follows its fibres %.2f [%.2f, %.2f] of what bare papyrus does (own slope there %.2f); without any one winding %.2f to %.2f; bare against bare %.2f [%.2f, %.2f]; forecast\'s strength, ink over bare %.2f' % (t, F(al), lo, hi, sc.sum() / sd.sum(), min(each), max(each), nn(al), *np.percentile(nn(r), (2.5, 97.5)), np.sqrt(sb.sum() / sd.sum())))
        if out is None: out = lo, hi, max(each), min(each), *np.percentile(nn(r), (2.5, 97.5))
    lo, hi, mx, mn, n0, n1 = out; print('  WORD:', 'NO WORD: bare against bare is off 1' if not n0 < 1 < n1 else 'LEVELLED BY HALF OR MORE: enough for the net\'s whole answer' if hi < .74 else 'LEVELLED, but less than half: a part of the answer at most' if hi < 1 and mx < 1 and lo > .71 else 'LEVELLED, how far is open' if hi < 1 and mx < 1 else 'NOT LEVELLED (less than a fifth)' if lo > .88 else 'NOT KNOWN')
if __name__ == '__main__': dict(plants=plants, rows=rows, word=word)[sys.argv[1]](*sys.argv[2:])

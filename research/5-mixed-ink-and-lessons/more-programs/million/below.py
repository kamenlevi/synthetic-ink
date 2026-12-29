"""below.py pack FOLDER | live DIR LIST ROWS SEED PLANS: made ink (label 1) less bare papyrus (label 0) 8 to 80 px beside it, and the twins' laid bare pieces likewise, by layers 0-3 4-7 8-10 11-13 14-16, mean over rows and 2 standard errors. live: rows made in memory only, by food0139's old Plan and by Suited, from one bank and one seed. No reader."""
import sys, json, numpy as np; sys.path.insert(0, 'LABS/million/code'); import food0139 as Q; F, M = Q.F, Q.M; Z = (slice(0, 4), slice(4, 8), slice(8, 11), slice(11, 14), slice(14, 17))
def one(x, y, z, yb):
    k = y == 1; d = M.dist(~k); ring = (d >= 8) & (d <= 80) & (y == 0) & (yb == 0); f = lambda v: np.array([v[l][:, k].mean() - v[l][:, ring].mean() for l in Z]); return np.r_[f(x), f(z)] if k.sum() > 300 and ring.sum() > 300 else None
def tell(n, r): r = np.array([v for v in r if v is not None]); m, e = r.mean(0), 2 * r.std(0) / len(r) ** .5; d = r[:, :5] - r[:, 5:]; print(f'{n:8s} {len(r)} rows | ink', ' '.join(f'{a:+.1f}({b:.1f})' for a, b in zip(m[:5], e[:5])), '| twin', ' '.join(f'{a:+.1f}({b:.1f})' for a, b in zip(m[5:], e[5:])), '| ink less twin', ' '.join(f'{a:+.1f}({b:.1f})' for a, b in zip(d.mean(0), 2 * d.std(0) / len(r) ** .5)), flush=True)
def why(B, r, o):
    h = r['hosts'][0]; E = Q.E
    for p in r['pieces'][::3]:
        q = (slice(p[1] - E, p[1] + E + 1), slice(p[2] - E, p[2] + E + 1)); v = np.asarray(B.V[(B.row[p[0]], slice(11, 17), *q)]).mean(0, dtype=np.float32); k = B.sd[p[0]][q] <= 0; b = (B.y[p[0]][q] == 0); m = float(B.deep[p[0], p[1] >> 2, p[2] >> 2]); g = float(B.deep[h[0], min(max((h[1] + p[7]) // 4, 0), 255), min(max((h[2] + p[8]) // 4, 0), 255)]); o.append((m - g, float(v[k].mean()) - m if k.any() else 0., float(v[b].mean()) - m if b.sum() > 50 else np.nan, m))


if sys.argv[1] == 'pack':
    A = [np.load(f'{sys.argv[2]}/{k}.npy', mmap_mode='r') for k in ('v', 'b', 'v_bare', 'b_bare')]; tell('pack', [one(*(np.array(a[i]) for a in A)) for i in range(0, len(A[0]), 4)])
else:
    d, l, n, seed = sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]); F.LARGE = True; B = Q.Bank(d, l); print('bank', flush=True)
    for name, C in [(k, getattr(Q, k)) for k in sys.argv[6].split(',')]:
        P = C(B, seed, even=.05); o = []; e = []; W_ = []; G_ = []; t = Q.F.time.process_time()
        for i in range(n): r = P.next(); o.append(one(*F.paint(B, r))); e.append(len(r['pieces']) / len(r['parts'])); why(B, r, W_); G_.append(r['hosts'][0]); B.fresh() if i % 5 == 4 else 0
        w = np.array(W_); print('   pieces: papyrus under the donor (52 px mean, layers 11-16) less the ground there', f'{w[:, 0].mean():+.1f}', '| the donor\'s ink px less that mean', f'{w[:, 1].mean():+.1f}', '| its bare px less it', f'{np.nanmean(w[:, 2]):+.1f}', '| by third of the pieces\' own mean', [round(float(v.mean()), 1) for v in np.array_split(w[np.argsort(w[:, 3]), 1], 3)]); [tell(f'{name[:4]} {j + 1}/3', v) for j, v in enumerate((o[:n // 3], o[n // 3:2 * n // 3], o[2 * n // 3:]))]; tell(name, o); print('   spots used', len({(P.B.names[a], b, c) for a, b, c in G_}), 'in', len({a for a, _, _ in G_}), 'windows'); print(f'   pieces an outline {np.mean(e):.1f}, level {P.level}, given up {P.bad}, {(Q.F.time.process_time() - t) / n * 1e3:.0f} ms a row', flush=True)

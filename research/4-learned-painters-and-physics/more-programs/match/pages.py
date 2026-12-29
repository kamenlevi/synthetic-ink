""""""
import sys; sys.path.insert(0, 'LABS/match/code'); from base import *; import clearink9 as I, cpaint as P, hashlib; from read_clear import Boot
tab, s = sys.argv[1:3]; md = hashlib.md5(open(tab, 'rb').read()).hexdigest(); S = Side(s); ID = np.load(f'LABS/loop_r5/out/PAGES_{s}.npz')['ID'][:, 16:144, 16:144]; E = [0, 2, 4, 6, 9, 13, 18, 24, 99]; J = np.random.default_rng([900070, ord(s)]).permutation(S.n)[:len(ID)]
def stat(x, y, d, ok):
    o = np.full((9, 2, 2, 17), np.nan)
    for a, v in enumerate((x, y)):
        f = (v - P.G(v, 2.)) ** 2
        for b in range(9):
            k = ok & ((d >= E[b]) & (d < E[b + 1]) if b < 8 else d >= 2)
            if k.sum() >= 40: o[b, a] = f[k].mean(0), v[k].mean(0)
    return o
pg, rl, dp, hd = [], [], [], []
for id_, i in zip(ID, J):
    A = S.x(i); B = A[1]; x = np.moveaxis(B, 0, -1).astype(np.float32); O = np.zeros(B.shape); D = np.full(B.shape[1:], -99.); 
    for g in np.unique(id_[id_ > 0]):
        K = id_ == g; sd = I.signed(K); w = np.where(sd < 11, P.weight(sd), 0); n = I.paint(B, K, w, 8, 1., int(i) * 100 + int(g), tab, md); O = np.where(abs(n) > abs(O), n, O); D = np.where(K, -sd, D)
    y = np.moveaxis(np.clip(np.rint(B + O), 0, 255), 0, -1).astype(np.float32); pg.append(stat(x, y, D, BOX & ~S.bad[i])); q = D[(D >= 0) & BOX]; dp.append((q >= 18).mean() if len(q) else np.nan); rl.append(stat(x, np.moveaxis(A[0], 0, -1).astype(np.float32), -S.sd[i], BOX)); q = -S.sd[i][(S.sd[i] <= 0) & BOX]; hd.append((q >= 18).mean() if len(q) else np.nan)
pg, rl = np.stack(pg), np.stack(rl); pl = S.place[J]; B0 = Boot(pl); t = lambda v: '%+.3f [%+.3f, %+.3f]' % B0(v)[:3]; print(s, tab.split('/')[-1], md, '| share of ink 18 px or deeper: pages %.2f, real %.2f' % (np.nanmean(dp), np.nanmean(hd)))
for nm, l in (('8-12', slice(8, 13)), ('13-16', slice(13, 17)), ('4-7', slice(4, 8))):
    print('layers', nm, '| px inside | fine detail: real | paint on pages | gap || brightness: real | paint')
    for b in [8, 0, 1, 2, 3, 4, 5, 6, 7]:
        f = lambda o: .5 * np.log(o[:, b, 1, 0, l].mean(-1) / o[:, b, 0, 0, l].mean(-1)); m = lambda o: (o[:, b, 1, 1, l] - o[:, b, 0, 1, l]).mean(-1); r, p = f(rl), f(pg); g = np.nanmean(r) - np.nanmean(p); k = [np.nanmean(np.where(w[:, None].T > 0, r, np.nan)) for w in ()]; W = B0.W; bm = lambda v: (W[:, np.isfinite(v)] @ v[np.isfinite(v)]) / W[:, np.isfinite(v)].sum(1); gb = bm(r) - bm(p); print(f"  {'2+ (core)' if b == 8 else '%d-%d' % (E[b], E[b + 1]):10s}| {t(r)} | {t(p)} | {g:+.3f} [{np.quantile(gb, .025):+.3f}, {np.quantile(gb, .975):+.3f}] || {t(m(rl))} | {t(m(pg))}")

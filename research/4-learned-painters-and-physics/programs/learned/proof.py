"""lab learned proof.py: guards of PLAN.md rev 2 on held-out places.
  paint SIDE | glass SIDE SEED | copies SIDE | read SIDE | dry SEED (time and memory only, prints no score) | test"""
import os, sys, json, time, hashlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import train as T; from train import *
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); ARMS = ['real', 'bare1', 'bare2', 'L1', 'today', 'B1', 'B2', 'placebo', 'todayR', 'B1R', 'B2R']; NMAX = 400
XS, YS = (-7, -5, -3, -1, 1, 3, 5, 7, 11), (1, .833, .769, .667, .583, .500, .389, .269, 0); OFFS, AMP = (-1, 0, 1, 2), (.0647, .1040, .1243, .1040); TEX = .76; KM, KS, KLO = .75, .60, -.23
md5 = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest()
AR = {511: '45f512f4a065f72f6575cf5b534bec31', 512: '3bec8e6a3b434c0b5567d2ee3842839b', 513: '1c6d6d26196e1ef02946804e1e6e7e50'}
def gen(side, mode, f): return torch.load(f'{ROOT}/big/G_{side}_{mode}_{f}.pt', weights_only=False)
def net_of(G): n = Painter(); n.load_state_dict(G['net']); return n.eval()
def picked(M, seed=850500):
    n = len(M['place']); return np.sort(np.random.default_rng(seed).permutation(n)[:NMAX])
def surfaces():
    """today's surface layer: the painter's own median per host window (rows of listed even windows only are used)"""
    z = np.load('LABS/inkphys/out/crops/PAINT_v2c2off_B.npz'); s, h = z['s'], z['host'].astype(str); return {w: int(np.round(np.median(s[h == w]))) for w in np.unique(h)}
def today(B, K, sd, s, k):
    """today's rule rebuilt: B grey (17,H,W) float -> change in grey levels"""
    w = np.interp(sd, XS, YS); sup = w > 0; O = np.zeros_like(B)
    for o, A in zip(OFFS, AMP):
        z = s + o
        if 0 <= z < NL: mw = (B[z][sup] * w[sup]).sum() / w[sup].sum(); O[z][sup] = k * A * B[z][K].mean() * w[sup] * ((1 - TEX) + TEX * B[z][sup] / max(mw, 1))
    return O
def prof(x, sd):
    m = (sd <= 0)[:, None].float(); return (x * m).sum((2, 3)) / m.sum((2, 3))
def canon(K):
    """outline on a 24 x 24 grid over its box (soft), for the nearest-outline baseline"""
    import cv2; y, x = np.nonzero(K); k = K[y.min():y.max() + 1, x.min():x.max() + 1].astype(np.float32); s = max(k.shape); q = np.zeros((s, s), np.float32); a, b = (s - k.shape[0]) // 2, (s - k.shape[1]) // 2; q[a:a + k.shape[0], b:b + k.shape[1]] = k; return cv2.resize(q, (24, 24), interpolation=cv2.INTER_AREA).ravel()
def batches(a, n=8): return [a[i:i + n] for i in range(0, len(a), n)]
def paint_all(side):
    X, M = T.load(side); fd = T.folds(M['place']); pk = picked(M); S = surfaces(); f = f'{ROOT}/big/Y_{side}.npy'; Y = np.lib.format.open_memmap(f, 'w+', np.uint8, (len(pk), len(ARMS), 17, 96, 96)); C = np.stack([canon(k) for k in M['K']]); info = dict(folds=[]); pos = {int(i): j for j, i in enumerate(pk)}
    prf = np.zeros((len(fd), 3, 17), np.float32)
    for b in batches(np.arange(len(fd))):
        for s in range(3): x, _, _, sd, _, _ = get(X, M, b, [s] * len(b)); prf[b, s] = prof(x, sd).numpy()
    dprof = prf[:, 0] - prf[:, 1:].mean(1)
    for fo in range(3):
        G, Gp = gen(side, 'real', fo), gen(side, 'placebo', fo); net, npl = net_of(G), net_of(Gp); a, z = G['layers']; te = np.array([i for i in pk if fd[i] == fo]); tr = np.flatnonzero(fd != fo); assert set(tr.tolist()) == set(G['train'].tolist()); assert not set(M['place'][te]) & set(M['place'][tr])
        avg = dprof[tr].mean(0); r1 = np.array([tr[int(np.argmin(1 - np.minimum(C[i], C[tr]).sum(1) / np.maximum(C[i], C[tr]).sum(1) + .5 * np.abs(np.log(M['area'][i] / M['area'][tr]))))] for i in te]); ch = {k: [] for k in ('L1', 'today', 'B1', 'B2', 'placebo')}; red = 0; mean0 = float(G['shift'][a:z].mean()); store = {}
        for b in batches(np.arange(len(te))):
            i = te[b]; x, x8, h, sd, ok, st = get(X, M, i, [1] * len(i)); w = taper(sd)[:, None]; sdn = sd.numpy(); U = np.zeros((len(i), 17), np.float32); xt = extra(G, x, h, sd); base = prof(paint(net, x, h, sd, 'const', u=xt) - x, sd).numpy()[:, a:z].mean(1)
            for q, ii in enumerate(i):
                g = np.random.default_rng([850400, int(ii)])
                for t in range(50):
                    U[q] = G['U'] @ g.standard_normal(17); 
                    if base[q] + U[q, a:z].mean() >= .25 * mean0: break
                    red += 1
            ys = dict(L1=paint(net, x, h, sd, 'const', u=xt + torch.from_numpy(U)), placebo=paint(npl, x, h, sd, 'const', u=extra(Gp, x, h, sd) + torch.from_numpy((np.stack([np.random.default_rng([850450, int(ii)]).standard_normal(17) for ii in i]) @ Gp['U'].T).astype(np.float32))))
            ys['B1'] = x + w * torch.from_numpy(dprof[r1[b]])[:, :, None, None]; ys['B2'] = x + w * torch.from_numpy(avg)[None, :, None, None]; ky = []
            for q, ii in enumerate(i):
                g = np.random.default_rng([850460, int(ii)]); k = -9.
                while k < KLO: k = KM + KS * g.standard_normal()
                ky.append(today(x8[q].numpy().astype(np.float64), M['K'][ii], sdn[q], S.get(str(M['win'][ii]), 7), k) / float(st[q, 1]))
            ys['today'] = x + torch.from_numpy(np.stack(ky)).float()
            for k_, y in ys.items(): ch[k_].append(prof(y - x, sd).numpy())
            store[int(b[0])] = {k_: (ys[k_] - x) for k_ in ('today', 'B1', 'B2')}
            for q, ii in enumerate(i):
                j = pos[int(ii)]; Y[j, 0], Y[j, 1], Y[j, 2] = X[ii, 0], X[ii, 1], X[ii, 2]
                blank = paint(net, x[q:q + 1], h[q:q + 1], sd[q:q + 1], 'const', ink=False, u=xt[q:q + 1]); assert torch.equal(to8(blank, x8[q:q + 1], st[q:q + 1], blank != x[q:q + 1])[0], x8[q]), 'GUARD 4 FAILED'
            for k_, y in ys.items():
                v = to8(y, x8, st, y != x).numpy()
                for q, ii in enumerate(i): Y[pos[int(ii)], ARMS.index(k_)] = v[q]
        ch = {k_: np.concatenate(v) for k_, v in ch.items()}; amt = {k_: float(v[:, a:z].mean()) for k_, v in ch.items()}; fac = {k_: amt['L1'] / amt[k_] for k_ in ('today', 'B1', 'B2')}
        for b in batches(np.arange(len(te))):
            i = te[b]; x, x8, _, _, _, st = get(X, M, i, [1] * len(i))
            for k_ in fac:
                y = x + fac[k_] * store[int(b[0])][k_]; v = to8(y, x8, st, y != x).numpy()
                for q, ii in enumerate(i): Y[pos[int(ii)], ARMS.index(k_ + 'R')] = v[q]
        info['folds'].append(dict(fold=fo, letters=len(te), kind=G['kind'], step=G['step'], placebo_kind=Gp['kind'], layers=[a, z - 1], redraws=red, amount=amt, rescale=fac, mean_change={k_: np.round(v.mean(0), 4).tolist() for k_, v in ch.items()})); print(json.dumps({k: v for k, v in info['folds'][-1].items() if k != 'mean_change'}), flush=True)
    Y.flush(); info.update(n=len(pk), arms=ARMS, code={c: md5(f'{ROOT}/code/{c}') for c in ('prep.py', 'lst.py', 'train.py', 'proof.py')}); json.dump(info, open(f'{ROOT}/out/PAINT_{side}.json', 'w'), indent=1)
def reader(seed):
    F = 'LABS/first_painters/'; [sys.path.insert(0, p) for p in (f'{F}/code/proxy4',)]; import a3data as A, stem3; cg5, px, a2, run = A.frozen(); stem3.add(px, a2); stem3.full_precision()
    f = f'{F}/data/pod_out/r2-ar-{seed}/out/T3__R2AR__0B__s{seed}.pt'; assert md5(f) == AR[seed], 'REFUSED: not the listed AR weight'; m = px.build_net(a2.NETS['HS']); m.load_state_dict(torch.load(f, map_location='cpu')); return m.eval(), px
def glass(side, seed, dry=False):
    seed = int(seed); t0 = time.time(); m, px = reader(seed); X, M = T.load(side); pk = picked(M)[:6 if dry else None]; Y = np.load(f'{ROOT}/big/Y_{side}.npy', mmap_mode='r') if not dry else np.stack([np.concatenate([X[i], X[i], X[i], X[i][:2]]) for i in pk]); P = []; K = M['K'][pk]
    for j, i in enumerate(pk):
        a, b = M['st'][i]; x = (torch.from_numpy(np.array(Y[j])).float() - a) / b
        with torch.no_grad(): p = torch.sigmoid(torch.cat([m(q) for q in x.split(2)])).numpy()
        P.append([px.smooth(q)[K[j]].astype(np.float32) for q in p])
    if dry: print(f'dry: {len(pk)} letters x {len(ARMS)} crops in {time.time() - t0:.1f} s'); return
    pool = np.sort(np.concatenate([np.concatenate([p[1], p[2]]) for p in P])); r = np.array([[np.searchsorted(pool, q, 'left').mean() * .5 + np.searchsorted(pool, q, 'right').mean() * .5 for q in p] for p in P]) / len(pool); np.savez(f'{ROOT}/out/GLASS_{side}_{seed}.npz', r=r, place=M['place'][pk], idx=pk); print('GLASS', side, seed, len(pk), 'letters', f'{time.time() - t0:.0f} s')
def look(x, y, K):
    """(letter - bare) in IQR units pooled to 17 x 6 x 6 cells of the outline's box, px of the outline only"""
    a, b = np.nonzero(K); d = (x - y)[:, a, b]; q = (a - a.min()) * 6 // (np.ptp(a) + 1) * 6 + (b - b.min()) * 6 // (np.ptp(b) + 1); n = np.bincount(q, minlength=36); o = np.stack([np.bincount(q, v, 36) for v in d]) / np.maximum(n, 1); o[:, n < 5] = 0; return o.ravel().astype(np.float32)
def nnd(a, b, mu, skip=None):
    n = lambda v: (v - mu) / np.linalg.norm(v - mu, axis=1, keepdims=True); d = 1 - n(a) @ n(b).T
    if skip is not None: d[np.arange(len(a)), skip] = 9
    return d.min(1)
def copies(side):
    """guard 2: held-out outlines, own training outlines on new papyrus, and the replay control"""
    X, M = T.load(side); fd = T.folds(M['place']); pk = picked(M); Y = np.load(f'{ROOT}/big/Y_{side}.npy', mmap_mode='r'); pos = {int(i): j for j, i in enumerate(pk)}; N = lambda v, i: (v.astype(np.float32) - M['st'][i, 0]) / M['st'][i, 1]; LK = np.stack([look(N(X[i, 0], i), N(X[i, 2], i), M['K'][i]) for i in range(len(fd))]); R = dict(real=[], held=[], own=[], replay=[]); pl = {k: [] for k in R}
    for fo in range(3):
        G = gen(side, 'real', fo); net = net_of(G); tr, te = np.flatnonzero(fd != fo), np.array([i for i in pk if fd[i] == fo]); mu = LK[tr].mean(0); g = np.random.default_rng([850600, fo]); ow, re, who = [], [], []
        for j in g.permutation(tr):
            for h in g.permutation(te)[:60]:
                near = M['sd'][j] <= REACH
                if not (M['hide'][h, 1][near].any() or M['hide'][h, 2][near].any()): break
            else: continue
            x, _, hd, _, _, _ = get(X, M, [h], [1]); sd = torch.from_numpy(M['sd'][j])[None]; u = torch.from_numpy((G['U'] @ g.standard_normal(17)).astype(np.float32))[None]; y = paint(net, x, hd, sd, 'const', u=extra(G, x, hd, sd) + u)[0].numpy(); ref = N(X[h, 2], h); w = taper(sd).numpy()
            ow.append(look(y, ref, M['K'][j])); re.append(look(x[0].numpy() + w * (N(X[j, 0], j) - N(X[j, 1], j)), ref, M['K'][j])); who.append(M['place'][h])
            if len(ow) >= 130: break
        hl = np.stack([look(N(Y[pos[int(i)], 3], i), N(X[i, 2], i), M['K'][i]) for i in te])
        for k, v, p in (('real', LK[te], M['place'][te]), ('held', hl, M['place'][te]), ('own', np.stack(ow), np.array(who)), ('replay', np.stack(re), np.array(who))): R[k].append(nnd(v, LK[tr], mu)); pl[k].append(p)
    R = {k: np.concatenate(v) for k, v in R.items()}; pl = {k: np.concatenate(v) for k, v in pl.items()}; th = float(np.quantile(R['real'], .06)); g = np.random.default_rng(850700); o = dict(threshold=th)
    for k in R:
        u = np.unique(pl[k]); ix = [np.flatnonzero(pl[k] == p) for p in u]; f = R[k] < th; b = [f[np.concatenate([ix[q] for q in g.integers(0, len(u), len(u))])].mean() for _ in range(2000)]; o[k] = dict(n=len(f), share=float(f.mean()), lo=float(np.quantile(b, .025)), hi=float(np.quantile(b, .975)), median=float(np.median(R[k])))
    o['control_ok'] = o['replay']['share'] >= .5; o['pass'] = bool(o['held']['hi'] <= .09 and o['own']['hi'] <= .09) if o['control_ok'] else None; json.dump(o, open(f'{ROOT}/out/COPIES_{side}.json', 'w'), indent=1); print(json.dumps(o, indent=1))
def boot(v, place, nb=4000, seed=850800):
    """v (k, seeds, letters) -> value and draws, (k,) and (nb, k): places and seeds redrawn, letter-weighted"""
    u, ix = np.unique(place, return_inverse=True); k, s, _ = v.shape; S = np.stack([[np.bincount(ix, v[a, b], len(u)) for b in range(s)] for a in range(k)]); n = np.bincount(ix, minlength=len(u)); g = np.random.default_rng(seed); o = np.empty((nb, k))
    for i in range(nb): p = g.integers(0, len(u), len(u)); q = g.integers(0, s, s); o[i] = S[:, q][:, :, p].sum((1, 2)) / (s * n[p].sum())
    return v.mean((1, 2)), o
def read(side):
    Z = [np.load(f'{ROOT}/out/GLASS_{side}_{s}.npz') for s in AR]; r = np.stack([z['r'] for z in Z]); place = Z[0]['place']; pk = Z[0]['idx']; bare = r[:, :, 1:3].mean(2); D = np.stack([r[:, :, a] - bare for a in range(len(ARMS))]); v, b = boot(D, place); I = {k: i for i, k in enumerate(ARMS)}; ci = lambda x, y: [float(x), float(np.quantile(y, .025)), float(np.quantile(y, .975))]
    O = dict(n=len(pk), places=len(np.unique(place)), D1={k: ci(v[i], b[:, i]) for k, i in I.items() if k not in ('bare1', 'bare2')}, minus={k: ci(v[I['L1']] - v[I[k]], b[:, I['L1']] - b[:, I[k]]) for k in ('today', 'todayR', 'B1', 'B1R', 'B2', 'B2R', 'placebo')}, share_of_real={k: ci(v[I[k]] / v[0], b[:, I[k]] / b[:, 0]) for k in ('L1', 'today', 'B1', 'B2')}, per_seed={k: D[i].mean(1).round(4).tolist() for k, i in I.items()})
    m = O['minus']; g3 = dict(c=O['D1']['real'][1] > 0, a=m['today'][1] > 0 and m['todayR'][1] > 0, b=all(m[k][1] > 0 for k in ('B1', 'B1R', 'B2', 'B2R')), d=O['D1']['placebo'][2] < .25 * O['D1']['L1'][0], e=O['share_of_real']['L1'][0] <= 1.15); O['guard3'] = g3; O['word'] = 'NO WORD (control failed)' if not g3['c'] else ('SEEN BETTER' + (', BEATS THE CHEAP WAY' if g3['b'] else '') if g3['a'] and g3['d'] and g3['e'] else 'NOT SHOWN')
    X, M = T.load(side); fd = T.folds(M['place']); Y = np.load(f'{ROOT}/big/Y_{side}.npy', mmap_mode='r'); J = json.load(open(f'{ROOT}/out/PAINT_{side}.json')); lay = {q['fold']: q['layers'] for q in J['folds']}; con = {k: [] for k in ('real', 'L1', 'today')}; rim, core = [], []
    for j, i in enumerate(pk):
        a, z = lay[int(fd[i])]; K = M['K'][i]; sd = M['sd'][i]; q = M['st'][i, 1]; f = lambda k: Y[j, I[k], a:z + 1][:, K].mean(); [con[k].append((f(k) - f('bare2')) / q) for k in con]; d = Y[j, 3].astype(np.float32) - Y[j, 1]; assert not d[:, sd > REACH].any(), 'GUARD 5 FAILED'; rim.append(d[a:z + 1][:, (sd > 5) & (sd < 11)].mean()); core.append(d[a:z + 1][:, K].mean())
    con = {k: np.array(x) for k, x in con.items()}; Q = lambda k, p: float(np.quantile(con[k], p)); red = sum(q['redraws'] for q in J['folds']) / len(pk); sr = float(con['L1'].std() / con['real'].std())
    O['guard5'] = dict(rim=float(np.mean(rim)), core=float(np.mean(core)), ok=bool(abs(np.mean(rim)) <= .5 * abs(np.mean(core)))); O['guard6'] = dict(real=[Q('real', .025), Q('real', .5), Q('real', .975)], L1=[Q('L1', .05), Q('L1', .5), Q('L1', .95)], today=[Q('today', .05), Q('today', .5), Q('today', .95)], spread_ratio=sr, redraw_share=red, range_ok=Q('L1', .05) >= Q('real', .025) and Q('L1', .95) <= Q('real', .975), spread_ok=.8 <= sr <= 1.25, redraw_ok=red <= .05); json.dump(O, open(f'{ROOT}/out/READ_{side}.json', 'w'), indent=1); print(json.dumps(O, indent=1))
def test():
    g = np.random.default_rng(0); r = []; pl = np.repeat(np.arange(40), 10); eff = np.array([.10, 0.])[:, None, None] + g.normal(0, .1, (2, 3, 400)) + g.normal(0, .02, 40)[pl]; v, b = boot(eff, pl); r += [('planted .10 found, its interval above 0', abs(v[0] - .1) < .02 and np.quantile(b[:, 0], .025) > 0), ('no effect: interval holds 0', np.quantile(b[:, 1], .025) < 0 < np.quantile(b[:, 1], .975))]
    K = np.zeros((96, 96), bool); K[30:60, 40:52] = True; sd = sdist(K); B = np.full((17, 96, 96), 100.) + g.normal(0, 5, (17, 96, 96)); t = today(B, K, sd, 7, .75); rise = [float(np.log1p(t[z][K].mean() / 100)) for z in range(17)]; r += [('today: 4 layers 6-9, nothing beyond 11 px', [z for z in range(17) if abs(rise[z]) > 1e-6] == [6, 7, 8, 9] and not t[:, sd >= 11].any()), ('today: summed log rise near the filed .24 (+-25 %)', abs(sum(rise) / .24 - 1) < .25)]; print('today rise sum', round(sum(rise), 3))
    a = g.normal(0, 1, (50, 612)); c = np.concatenate([a[:10] + .3 * g.normal(0, 1, (10, 612)), g.normal(0, 1, (30, 612))]); d = nnd(c, a, a.mean(0)); r.append(('copies are nearer than strangers', d[:10].max() < d[10:].min())); f = T.folds(np.array(['p%d' % (i // 7) for i in range(100)])); r.append(('a place never splits over folds', all(len(set(f[i:i + 7])) == 1 for i in range(0, 98, 7)))); [print('PASS' if b else 'FAIL', a) for a, b in r]; return all(b for _, b in r)
if __name__ == '__main__':
    c = sys.argv[1]; dict(paint=lambda: paint_all(sys.argv[2]), glass=lambda: glass(sys.argv[2], sys.argv[3]), copies=lambda: copies(sys.argv[2]), read=lambda: read(sys.argv[2]), dry=lambda: glass('B', sys.argv[2], True), test=lambda: sys.exit(0 if test() else 1))[c]()

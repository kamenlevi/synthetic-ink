"""lab learned2 check.py: CHECK.md. Is the fine pattern of a real letter ink, papyrus, or just a crisp edge?
"""
import sys, os, json, time; L1 = 'LABS/learned/code'; sys.path.insert(0, L1); import proof as P, prep as Q; from proof import *; import torch.nn.functional as F
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); KIT = f'{Q.KITS}/kit_P4B'; C = 48; RC = 11; EPS = 1e-3
ARMS2 = ['real', 'bare1', 'bare2', 'own', 'bare', 'match', 'amp', 'quiet', 'near', 'shift6', 'shift12', 'edge', 'sharp', 'core', 'rim', 'layin', 'layout', 'gauss', 'gaussbare']; IN = slice(7, 13)
def low(v, sig=2.):
    r = torch.arange(-6, 7).float(); g = torch.exp(-r ** 2 / (2 * sig * sig)); g /= g.sum(); q = F.pad(v[:, None], (6,) * 4, mode='reflect'); return F.conv2d(F.conv2d(q, g[None, None, :, None]), g[None, None, None, :])[:, 0]
fine = lambda v: v - low(v); rms = lambda f, K: f[:, K].pow(2).mean(1).sqrt()
def letters(): X, M = T.load('B'); return X, M, np.random.default_rng(850900).permutation(P.picked(M))[:200]
def stores(): return json.load(open(f'{KIT}/STORES.json'))['stores'], np.load(f'{KIT}/sv_0.npy', mmap_mode='r'), np.load(f'{KIT}/t_0.npy', mmap_mode='r'), np.load(f'{KIT}/pap_0.npy', mmap_mode='r')
def cut(v, y, x): return torch.from_numpy(np.array(v[:, y - C:y + C, x - C:x + C]).astype(np.float32))
def sites():
    """for each letter: the bare site (of up to 60, same window) whose fine texture is nearest in strength, and the nearest bare site on the same rows"""
    t0 = time.time(); X, M, pk = letters(); st, sv, TT, PB = stores(); O = np.full((len(pk), 2, 2), -1); dist = np.full(len(pk), np.nan); order = np.argsort(M['win'][pk], kind='stable'); last = None; g = np.random.default_rng(880000)
    for j in order:
        i = pk[j]; w = str(M['win'][i])
        if w != last:
            v = np.array(sv[st[w][1]]); t = np.array(TT[st[w][1]]); H, W = t.shape; pap = np.unpackbits(np.array(PB[st[w][1]]), axis=-1).astype(bool)[:, :W]; free = (t < 64) & pap & ((v == 0).mean(0) < .5); last = w
        cy, cx = M['yx'][i, 0]; assert np.array_equal(v[:, cy - C:cy + C, cx - C:cx + C], X[i, 0]), 'letter crop not found again'
        sd = M['sd'][i]; nr = sd <= RC; K = torch.from_numpy(M['K'][i]); ok = lambda y, x: C <= y <= H - C and C <= x <= W - C and free[y - C:y + C, x - C:x + C][nr].all(); tgt = torch.log(rms(fine(cut(v, cy, cx)), K) + .5); best = (9e9, None); n = 0
        for _ in range(4000):
            y, x = int(g.integers(C, H - C + 1)), int(g.integers(C, W - C + 1))
            if max(abs(y - cy), abs(x - cx)) < 24 or max(abs(y - M['yx'][i, 2, 0]), abs(x - M['yx'][i, 2, 1])) < 24 or not ok(y, x): continue
            q = float((torch.log(rms(fine(cut(v, y, x)), K) + .5) - tgt).pow(2).mean()); n += 1
            if q < best[0]: best = (q, (y, x))
            if n >= 60: break
        if best[1]: O[j, 0] = best[1]; dist[j] = best[0] ** .5
        c = [(abs(dx) + abs(dy) / 10, cy + dy, cx + dx) for dx in range(-240, 241, 4) for dy in range(-24, 25, 8) if abs(dx) >= 24]
        for _, y, x in sorted(c):
            if ok(y, x): O[j, 1] = (y, x); break
    np.savez(f'{HERE}/out/SITES.npz', yx=O, dist=dist, pk=pk); d = O[:, 1, 1] - M['yx'][pk, 0, 1]; h = O[:, 1, 0] >= 0; print('match found', int((O[:, 0, 0] >= 0).sum()), 'rms log distance', np.round(np.nanpercentile(dist, [10, 50, 90]), 3), '| near found', int(h.sum()), 'median px away', float(np.median(np.abs(d[h]))), f'{time.time() - t0:.0f} s')
def gauss(cov_of, spec_of, K, g):
    """random texture with the in-plane spectrum of spec_of and the layer covariance cov_of has inside K; no pattern is copied"""
    A = torch.fft.fft2(spec_of).abs().pow(2).mean(0).sqrt(); z = torch.fft.ifft2(torch.fft.fft2(torch.from_numpy(g.standard_normal((17, 96, 96)).astype(np.float32))) * A).real; z = z / z.std((1, 2), keepdim=True); q = cov_of[:, K]; q = q - q.mean(1, keepdim=True); R = q @ q.T / q.shape[1] + EPS * torch.eye(17); return torch.einsum('ab,bhw->ahw', torch.linalg.cholesky(R), z)
def arms(v, c, K, sd, yx, site, sg):
    """v window (17,H,W), c the three stored crops, -> (19,17,96,96) grey levels, and which arms exist"""
    r, b1, b2 = [torch.from_numpy(c[q].astype(np.float32)) for q in range(3)]; w = T.taper(torch.from_numpy(sd))[None]; Kt = torch.from_numpy(K); S = torch.from_numpy(sd); fr, f1, f2 = fine(r), fine(b1), fine(b2); have = np.ones(len(ARMS2), bool); g = np.random.default_rng([881000, sg]); H, W = v.shape[1:]
    put = lambda f, m=1.: b2 + w * m * (f - f2); sc = lambda f, ref: f * (rms(ref, Kt) / rms(f, Kt).clamp(min=.05)).clamp(.1, 10)[:, None, None]; O = [r, b1, b2, put(fr), put(f1)]
    if site[0, 0] >= 0: O.append(put(sc(fine(cut(v, *site[0])), fr)))
    else: O.append(b2); have[5] = False
    O += [put(sc(f1, fr)), put(sc(fr, f2))]
    if site[1, 0] >= 0: O.append(put(fine(cut(v, *site[1]))))
    else: O.append(b2); have[8] = False
    for k in (6, 12):
        a = g.uniform(0, 2 * np.pi); y, x = int(np.clip(yx[0, 0] + round(k * np.sin(a)), C, H - C)), int(np.clip(yx[0, 1] + round(k * np.cos(a)), C, W - C)); O.append(put(fine(cut(v, y, x))))
    d = (r[:, Kt].mean(1) - .5 * (b1[:, Kt].mean(1) + b2[:, Kt].mean(1)))[:, None, None]; soft = torch.sigmoid(-S / .7)[None]; O += [b2 + fine(d * soft.expand(17, 96, 96)), b2 + d * soft]          # a flat stroke with a crisp edge: its fine part alone, and whole
    m = (((-S) - 2) / 4).clamp(0, 1)[None]; O += [put(fr, m), put(fr, 1 - m)]; L = torch.zeros(17, 1, 1); L[IN] = 1; O += [put(fr, L), put(fr, 1 - L), put(gauss(fr, f1, Kt, g)), put(gauss(f1, f1, Kt, g))]; return torch.stack(O).round().clamp(0, 255), have
def score(seed):
    t0 = time.time(); m, px = reader(int(seed)); X, M, pk = letters(); st, sv, _, _ = stores(); Z = np.load(f'{HERE}/out/SITES.npz'); assert np.array_equal(Z['pk'], pk); Pp, H = [], []
    for j, i in enumerate(pk):
        sv = np.load(f'{KIT}/sv_0.npy', mmap_mode='r'); a, b = M['st'][i]; A, h = arms(sv[st[str(M['win'][i])][1]], np.array(X[i, :3]), M['K'][i], M['sd'][i], M['yx'][i], Z['yx'][j], int(i)); x = (A - a) / b
        with torch.no_grad(): p = torch.sigmoid(torch.cat([m(q) for q in x.split(2)])).numpy()
        Pp.append([px.smooth(q)[M['K'][i]].astype(np.float32) for q in p]); H.append(h)
    pool = np.sort(np.concatenate([np.concatenate(p[1:3]) for p in Pp])); r = np.array([[(np.searchsorted(pool, q, 'left').mean() + np.searchsorted(pool, q, 'right').mean()) / 2 for q in p] for p in Pp]) / len(pool); np.savez(f'{HERE}/out/CHECK_{seed}.npz', r=r, have=np.array(H), place=M['place'][pk]); print('CHECK', seed, len(pk), f'{time.time() - t0:.0f} s')
def rd():
    Z = [np.load(f'{HERE}/out/CHECK_{s}.npz') for s in AR]; r = np.stack([z['r'] for z in Z]); have, place = Z[0]['have'], Z[0]['place']; I = {k: i for i, k in enumerate(ARMS2)}; u, ix = np.unique(place, return_inverse=True); g = np.random.default_rng(882000); B = [(g.integers(0, len(u), len(u)), g.integers(0, 3, 3)) for _ in range(4000)]; O = {}
    for k in ARMS2[3:]:
        h = have[:, I[k]]; f = lambda a: np.stack([np.bincount(ix[h], (r[s][h, a] - r[s][h, 2]), len(u)) for s in range(3)]); num, own, rl = f(I[k]), f(I['own']), f(0); n = np.bincount(ix[h], minlength=len(u)); D = np.array([[q[s][:, p].sum() / (3 * n[p].sum()) for q in (num, own, rl)] for p, s in B]); v = [q.sum() / (3 * n.sum()) for q in (num, own, rl)]; ci = lambda a, y: [float(a), float(np.quantile(y, .025)), float(np.quantile(y, .975))]
        O[k] = dict(n=int(h.sum()), S=ci(v[0], D[:, 0]), of_own=ci(v[0] / v[1], D[:, 0] / D[:, 1]), of_real=ci(v[0] / v[2], D[:, 0] / D[:, 2]), own_minus=ci(v[1] - v[0], D[:, 1] - D[:, 0])); q = O[k]; print(f"{k:10s} n {q['n']:3d}  S {np.round(q['S'], 3)}  of own {np.round(q['of_own'], 2)}  of real {np.round(q['of_real'], 2)}")
    o = lambda k: O[k]['of_own']; ctl = O['own']['of_real'][0] >= .5 and O['own']['S'][1] > 0 and (O['bare']['S'][1] <= 0 <= O['bare']['S'][2] or o('bare')[2] < .25); st_no = o('match')[2] < .5 and o('amp')[2] < .5 and o('quiet')[1] > .5; st_yes = o('match')[1] > .5 or o('amp')[1] > .5; ed_no = o('edge')[2] < .5; ed_yes = o('edge')[1] > .5; pl = o('near')[2] < .25 and O['shift12']['own_minus'][1] > 0; W = dict(control=bool(ctl), not_just_stronger_texture=bool(st_no), is_stronger_texture=bool(st_yes), not_just_a_crisp_edge=bool(ed_no), is_a_crisp_edge=bool(ed_yes), tied_to_the_letters_place=bool(pl)); print(W); json.dump(dict(words=W, arms=O), open(f'{HERE}/out/CHECK.json', 'w'), indent=1)
def lines():
    """do the teacher's marks know the text lines? rows are called line / gap from the marks of the OTHER side of the window (128 px apart), then counted here"""
    import csv; R = Q.donors('B'); st, _, TT, _ = stores(); by = {}; [by.setdefault(r['window'], []).append(r) for r in R]; rows = []; cl = [(120, 400), (400, 1000), (1000, 1e9), (120, 1e9)]; k33 = np.ones(33) / 33
    for w, rr in sorted(by.items()):
        t = np.array(TT[st[w][1]]) >= 128; q = dict(place=rr[0]['place'], line=0, gap=0, mline=0, mgap=0, n=np.zeros((2, 4)))
        for a, b in ((slice(0, 448), slice(576, 1024)), (slice(576, 1024), slice(0, 448))):
            d = np.convolve(np.pad(t[:, a].mean(1), 16, mode='edge'), k33, 'valid'); ln, gp = d >= .25, d <= .01; e = np.diff(np.r_[0, gp.astype(int), 0]); s, z = np.flatnonzero(e == 1), np.flatnonzero(e == -1); gp[:] = False
            for y0, y1 in zip(s, z):
                if y1 - y0 >= 64: gp[y0:y1] = True
            q['line'] += ln.sum() * 448; q['gap'] += gp.sum() * 448; q['mline'] += t[ln][:, b].sum(); q['mgap'] += t[gp][:, b].sum()
            for r in rr:
                y, x, A = int(r['y']), int(r['x']), int(r['area'])
                if b.start <= x < b.stop and (ln[y] or gp[y]):
                    for c, (lo, hi) in enumerate(cl): q['n'][int(gp[y]), c] += lo <= A < hi
        rows.append(q)
    u = sorted({q['place'] for q in rows}); S = {p: np.zeros(12) for p in u}
    for q in rows: S[q['place']] += np.r_[q['line'], q['gap'], q['mline'], q['mgap'], q['n'].ravel()]
    S = np.stack([S[p] for p in u]); g = np.random.default_rng(883000); f = lambda s: np.r_[(s[3] / s[1]) / (s[2] / s[0]), (s[8:12] / s[1]) / (s[4:8] / s[0])]; v = f(S.sum(0)); b = np.array([f(S[g.integers(0, len(u), len(u))].sum(0)) for _ in range(4000)]); O = {}
    for i, k in enumerate(['marked area', 'faint pieces 120-400 px', 'faint pieces 400-1000 px', 'faint pieces over 1000 px', 'all faint pieces']): O[k] = [float(v[i]), float(np.quantile(b[:, i], .025)), float(np.quantile(b[:, i], .975))]; print(f'{k:28s} gap / line per area {np.round(O[k], 3)}')
    T_ = S.sum(0); print('windows', len(rows), 'places', len(u), 'line Mpx', round(T_[0] / 1e6, 1), 'gap Mpx', round(T_[1] / 1e6, 1), 'pieces on lines', T_[4:8], 'in gaps', T_[8:12]); a = O['all faint pieces']; W = 'THE MARKS KNOW THE LINES' if a[2] < .15 else 'THE MARKS DO NOT' if a[1] > .5 else 'UNCLEAR'; print(W); json.dump(dict(word=W, ratio=O, sums=T_.tolist()), open(f'{HERE}/out/LINES.json', 'w'), indent=1)
def test():
    g = np.random.default_rng(0); r = []; bl = lambda s: ndi_g(g.standard_normal((17, 1024, 1024)), s); K = np.zeros((96, 96), bool); K[30:66, 40:56] = True; sd = Q.sdist(K).astype(np.float32); v = np.clip(120 + 12 * bl(1.), 0, 255); v[7:11, 300 - 18:300 + 18, 300 - 8:300 + 8] += 3 * 12 * g.standard_normal((4, 36, 16)) * .5; v = np.round(np.clip(v, 0, 255)).astype(np.uint8); yx = np.array([[300, 300], [600, 600], [700, 300]]); c = np.stack([v[:, y - C:y + C, x - C:x + C] for y, x in yx]); A, h = arms(v, c, K, sd, yx, np.array([[500, 500], [300, 400]]), 7); I = {k: i for i, k in enumerate(ARMS2)}; Kt = torch.from_numpy(K); b2 = A[2]; far = torch.from_numpy(sd >= RC); one = float((A[3:, :, far] - b2[None][:, :, far]).abs().max(1)[0].max()); R = lambda k: rms(fine(A[I[k]]), Kt)
    r += [('all 19 arms made', len(A) == len(ARMS2) and h.all()), ('nothing changes beyond 11 px, except the crisp stroke (its blur, under 1 grey)', one <= 1), ('own: fine part is the letter\'s', float((fine(A[3]) - fine(A[0]))[:, Kt].abs().mean()) < .35 * float((fine(A[2]) - fine(A[0]))[:, Kt].abs().mean())), ('own: smooth part stays the host\'s', float((low(A[3]) - low(b2)).abs().mean()) < .6), ('match and amp have the letter\'s strength, within 15 %', all(float((R(k) / R('real') - 1).abs().max()) < .15 for k in ('match', 'amp'))), ('quiet has the host\'s strength, within 15 %', float((R('quiet') / R('bare2') - 1).abs().max()) < .15), ('gauss has the letter\'s strength, within 25 %', float((R('gauss') / R('real') - 1).abs().max()) < .25), ('core + rim = own (within rounding)', float(((A[I['core']] - b2) + (A[I['rim']] - b2) - (A[3] - b2)).abs().max()) <= 1.5), ('layin changes only layers 7-12', not (A[I['layin']] - b2)[[0, 6, 13, 16]].any())]
    [print('PASS' if b else 'FAIL', a) for a, b in r]; return all(b for _, b in r)
def ndi_g(x, s): from scipy import ndimage as n; q = n.gaussian_filter(x, (0, s, s)); return q / q.std()
if __name__ == '__main__': c = sys.argv[1]; dict(sites=sites, score=lambda: score(sys.argv[2]), read=rd, lines=lines, test=lambda: sys.exit(0 if test() else 1))[c]()

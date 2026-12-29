"""lab halo (the lead lab, the painter lab item 1, report-only): is the letter-to-letter spread of 'halo 2-8' at real letters ink, or the place?

its letter loop is repeated unchanged (seeds 78 / 7802, the same filters). Nothing is painted, fitted or trained; no LIST_ea1, no V2, no reader, no GPU.
New, positions only, inside the SAME source window of each letter (PREREG.md):
  MOVED  = the letter's own outline K placed at the NEAREST bare place beside the letter (rings of 30-60, 60-90, 90-120, 120-160, 160-200 px, 150 tries each; amendment 2), where the teacher field has no ink (t >= 64) in K or within 4 px of it,
           K on papyrus at least as fully as at the real letter, rings passing fit_paintv's own pixel rules (>= 150 px at 16-34 and at 2-8 after far()).
  RANDOM = the same outline at a random spot of the same window, same rules.
  MSM    = MOVED, but only the ring pixels the real letter itself used (its own far() mask), report-only.

       halo_ctrl.py analyse OUT.json NPZ [NPZ ...] [--boot B]"""
import argparse, hashlib, json, os, sys, time
FN = 'LABS/first_painters/code/proxy4/next'; F4 = os.path.dirname(FN)
import cv2, numpy as np
FIT_MD5 = '099a845718955981eae6c25f5c5da5f7'
NAMES = ['grain 0-1', 'grain 1-2', 'grain 2-4', 'grain 4-8', 'halo 2-8', 'halo 8-14', 'layers together', 'strength']
KINDS = ('REAL', 'BLANK', 'MOVED', 'RANDOM', 'MSM'); ANN = ((30, 60), (60, 90), (90, 120), (120, 160), (160, 200))
def md5f(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()
#
blur = lambda a, s: a if s == 0 else np.stack([cv2.GaussianBlur(np.ascontiguousarray(x), (0, 0), s, borderType=cv2.BORDER_REFLECT) for x in a])
def far(T, pp, sd): return pp & (cv2.distanceTransform((~((T > 64) & (sd > 4))).astype(np.uint8), cv2.DIST_L2, 5) > 8)      # papyrus at least 8 px from any OTHER labelled ink
def num(X, K, sd, ok, st, w):
    X = (X.astype(np.float32) - st[0]) / st[1]; N = ok & (sd >= 16) & (sd <= 34); m = np.tensordot(w, X, 1); b = [blur(m[None], s)[0] for s in (0, 1, 2, 4, 8)]; o = [float(np.log((b[i] - b[i + 1])[K].var() / (b[i] - b[i + 1])[N].var())) for i in range(4)]
    for lo, hi in ((2, 8), (8, 14)): z = ok & (sd > lo) & (sd <= hi); o.append(float(m[z].mean() - m[N].mean()) if z.sum() > 30 else np.nan)
    k = X[:, K]; k = k - k.mean(1, keepdims=True); C = k @ k.T; C = C / np.sqrt(np.outer(np.diag(C), np.diag(C))); return o + [float(np.diag(C, 1).mean()), float(m[K].mean() - m[N].mean())]
def line(T, B, ok): d = np.nanmean(T[ok], 0) - np.nanmean(B[ok], 0); s = np.nanvar(T[ok], 0) - np.nanvar(B[ok], 0); return d, np.sign(s) * np.sqrt(np.abs(s))
# ---------------------------------------------------------------------------------------------------------------------
def measure(a):
    assert md5f(f'{FN}/fit_paintv.py') == FIT_MD5, 'REFUSED: fit_paintv.py is not 099a8457'
    sys.path[:0] = [FN, F4]; import gate4 as G, a3data as A, items3
    cv2.setNumThreads(1); c = a.cell; cg5, px, a2, run = A.frozen(); t0 = time.time(); D = A.Data(a.pack, int(c[0])); ink = G.Ink(f'{a.ink}/ink_{c}', c, a.pack, D, A.md5f(a.split), False); ink.kind = (1, 0, 0); P = type('P', (), dict(names=D.names))(); w = ink.q0;      # fit_paintv builds a third cg5.Pack only for its .names; main4so.Ink asserts Pack.names == D.names, so D.names is used (saves ~1 GB)
    un = lambda x, i: np.unpackbits(x[i]).reshape(160, 160).astype(bool); first = {}
    cut = lambda x, y, z: np.array(x[..., y:y + 160, z:z + 160]); R = a.reps; nf = len(NAMES); O = {k: [] for k in ('item', 'comp', 'win', 'host', 'place', 'scroll', 'REAL', 'BLANK', 'MOVED', 'RANDOM', 'MSM', 'pos_moved', 'pos_random', 'tries_moved', 'tries_random', 'n_real', 'n_blank', 'n_moved', 'n_random', 'n_msm', 'kpap_real', 'fringe28_real', 'other_ink40_real', 'ink40_moved', 'ink40_random', 'yx')}
    print(f'{c}: loaded in {time.time() - t0:.0f} s', flush=True)
    for i in np.random.default_rng([78, A.CELLS.index(c)]).permutation(len(ink.I)): first.setdefault(int(ink.I[i, 2]), int(i))
    for i in list(first.values())[:a.limit]:
        r = ink.I[i]; s, h = P.names[r[3]], P.names[r[6]]; K, M = un(ink.K, i), un(ink.M, i); X, B = cut(D.V(s), r[4], r[5]), cut(D.V(h), r[7], r[8]); sd = cv2.distanceTransform((~K).astype(np.uint8), cv2.DIST_L2, 5) - cv2.distanceTransform(K.astype(np.uint8), cv2.DIST_L2, 5)
        Ts, Ps = D.T(s), D.P(s); Tr, Pr = cut(Ts, r[4], r[5]), cut(Ps, r[4], r[5]); al, bl = far(Tr, Pr, sd), far(cut(D.T(h), r[7], r[8]), cut(D.P(h), r[7], r[8]), sd)
        if K.sum() < 150 or min((al & (sd >= 16) & (sd <= 34)).sum(), (bl & (sd >= 16) & (sd <= 34)).sum(), (al & (sd >= 2) & (sd <= 8)).sum()) < 150: continue
        e = np.asarray(ink.D[i] / 128., np.float32); lv = ink.level(i, e)
        if lv <= 1e-2: continue
        st_s, st_h = px.norm_stats(D, [s])[0], px.norm_stats(D, [h])[0]; cnt = lambda ok: ((ok & (sd > 2) & (sd <= 8)).sum(), (ok & (sd >= 16) & (sd <= 34)).sum())
        real, blank = num(X, K, sd, al, st_s, w), num(B, K, sd, bl, st_h, w); kp = float(Pr[K].mean()); Vs = D.V(s); H, W_ = Ts.shape
        def place(rng, mode):
            for t in range(750 if mode == 'MOVED' else 400):
                if mode == 'MOVED': lo_, hi_ = ANN[t // 150]; rho, th = rng.uniform(lo_, hi_), rng.uniform(0, 2 * np.pi); y, x = int(r[4]) + int(round(rho * np.sin(th))), int(r[5]) + int(round(rho * np.cos(th)))      # nearest bare place: 150 tries in each ring, 30-60 px first (amendment 2)
                else: y, x = int(rng.integers(0, H - 159)), int(rng.integers(0, W_ - 159))
                if not (0 <= y <= H - 160 and 0 <= x <= W_ - 160): continue
                Tc, Pc = Ts[y:y + 160, x:x + 160], Ps[y:y + 160, x:x + 160]
                if ((Tc >= 64) & (sd <= 4)).any() or Pc[K].mean() < kp: continue
                ok = far(Tc, Pc, sd)
                if (ok & (sd >= 16) & (sd <= 34)).sum() < 150 or (ok & (sd >= 2) & (sd <= 8)).sum() < 150: continue
                return y, x, Tc, ok, t + 1
            return None
        row = {k: [] for k in ('MOVED', 'RANDOM', 'MSM', 'pos_moved', 'pos_random', 'tries_moved', 'tries_random', 'n_moved', 'n_random', 'n_msm', 'ink40_moved', 'ink40_random')}
        for kind, seed in (('MOVED', 7810), ('RANDOM', 7820)):
            for k in range(R):
                q = place(np.random.default_rng([seed, i, k]), kind); lo = kind.lower()
                if q is None: row[kind].append([np.nan] * nf); row[f'pos_{lo}'].append((-1, -1)); row[f'tries_{lo}'].append(750 if kind == 'MOVED' else 400); row[f'n_{lo}'].append((0, 0)); row[f'ink40_{lo}'].append(-1)
                else:
                    y, x, Tc, ok, t = q; Xc = cut(Vs, y, x); row[kind].append(num(Xc, K, sd, ok, st_s, w)); row[f'pos_{lo}'].append((y, x)); row[f'tries_{lo}'].append(t); row[f'n_{lo}'].append(cnt(ok)); row[f'ink40_{lo}'].append(int(((Tc >= 64) & (sd <= 40)).sum()))
                if kind == 'MOVED':
                    if q is None: row['MSM'].append([np.nan] * nf); row['n_msm'].append((0, 0))
                    else:
                        okm = ok & al; n28, nN = cnt(okm)
                        if n28 > 30 and nN > 30:
                            with np.errstate(all='ignore'): row['MSM'].append(num(Xc, K, sd, okm, st_s, w))
                        else: row['MSM'].append([np.nan] * nf)
                        row['n_msm'].append((n28, nN))
        for k, v in row.items(): O[k].append(v)
        O['item'].append(i); O['comp'].append(int(r[2])); O['win'].append(s); O['host'].append(h); O['place'].append(str(D.seg[s])); O['scroll'].append(str(ink.sc[i])); O['REAL'].append(real); O['BLANK'].append(blank); O['n_real'].append(cnt(al)); O['n_blank'].append(cnt(bl)); O['kpap_real'].append(kp)
        O['fringe28_real'].append(int(((Tr >= 64) & (sd > 2) & (sd <= 8)).sum())); O['other_ink40_real'].append(int(((Tr > 64) & (sd > 4) & (sd <= 40)).sum())); O['yx'].append((int(r[4]), int(r[5])))
        if len(O['item']) % 25 == 0: print(f'  {len(O["item"])} letters, {time.time() - t0:.0f} s', flush=True)
    g = np.unique(O['place'], return_inverse=True)[1]; fit = np.isin(g, np.random.default_rng(7802).permutation(g.max() + 1)[::2])      # fit_paintv's own FIT / CHECK split by place
    Z = {k: np.array(v) for k, v in O.items()}; Z['fit'] = fit; Z['cell'] = np.array(c)
    np.savez_compressed(a.out, **Z, code=np.array(md5f(os.path.abspath(__file__))), fit_md5=np.array(FIT_MD5), split_md5=np.array(A.md5f(a.split)), reps=np.array(R), limit=np.array(a.limit))
    print(f'{c}: {len(O["item"])} letters, {g.max() + 1} places, FIT {fit.sum()} / CHECK {(~fit).sum()}, scrolls {dict(zip(*np.unique(O["scroll"], return_counts=True)))}, {time.time() - t0:.0f} s', flush=True)
# ---------------------------------------------------------------------------------------------------------------------
def wstats(x, W):
    """x (n, R) values (nan = none), W (B, n) letter weights -> mean, var per draw; each letter counts once, its draws share its weight"""
    v = ~np.isnan(x); r = v.sum(1); has = r > 0; x0 = np.where(v, x, 0.); a = np.where(has, x0.sum(1) / np.maximum(r, 1), 0.); b = np.where(has, (x0 ** 2).sum(1) / np.maximum(r, 1), 0.); W = W * has; s = W.sum(1); m = W @ a / s; return m, W @ b / s - m ** 2
def draws(keys, nb, seed):
    u, g = np.unique(keys, return_inverse=True); k = len(u); W = np.ones((nb + 1, len(keys)))
    rng = np.random.default_rng(seed)
    for j in range(nb): W[j + 1] = np.bincount(rng.integers(0, k, k), minlength=k)[g]
    return W
def ci(v): return [float(v[0]), float(np.nanpercentile(v[1:], 2.5)), float(np.nanpercentile(v[1:], 97.5))]
ssq = lambda d: np.sign(d) * np.sqrt(np.abs(d))
def compare(Z, sel, f, nb, seed, key='place'):
    """one line: halo-type feature f on the letters sel that have REAL, BLANK, MOVED and RANDOM values"""
    x = {k: (Z[k][:, None, f] if Z[k].ndim == 2 else Z[k][:, :, f]) for k in KINDS}; ok = sel & ~np.isnan(x['REAL'][:, 0]) & ~np.isnan(x['BLANK'][:, 0]) & (~np.isnan(x['MOVED'])).any(1) & (~np.isnan(x['RANDOM'])).any(1)
    if ok.sum() < 10: return dict(n=int(ok.sum()))
    W = draws(Z[key][ok], nb, seed); S = {k: wstats(x[k][ok], W) for k in KINDS}; vR, vB, vM, vX = S['REAL'][1], S['BLANK'][1], S['MOVED'][1], S['RANDOM'][1]
    o = dict(n=int(ok.sum()), places=int(len(np.unique(Z['place'][ok]))), windows=int(len(np.unique(Z['win'][ok]))), dropped=int((sel & ~ok).sum()))
    for k in KINDS: o[f'mean_{k}'] = ci(S[k][0]); o[f'sd_{k}'] = ci(np.sqrt(np.maximum(S[k][1], 0)))
    for k in ('REAL', 'MOVED', 'RANDOM', 'MSM'): o[f'excess_{k}'] = ci(ssq(S[k][1] - vB))          # the log's 'spread between letters': sign * sqrt(var kind - var BLANK)
    o['delta'] = ci(vR - vM); o['s_ink'] = ci(ssq(vR - vM)); o['f'] = ci((vM - vB) / (vR - vB)); o['delta_random'] = ci(vR - vX); o['s_ink_random'] = ci(ssq(vR - vX)); o['f_random'] = ci((vX - vB) / (vR - vB)); o['delta_moved_random'] = ci(vM - vX)
    m = ~np.isnan(x['MSM']).all(1) & ok
    if m.sum() >= 10: W2 = draws(Z[key][m], nb, seed + 1); S2 = {k: wstats(x[k][m], W2) for k in ('REAL', 'BLANK', 'MSM')}; o['msm'] = dict(n=int(m.sum()), delta=ci(S2['REAL'][1] - S2['MSM'][1]), s_ink=ci(ssq(S2['REAL'][1] - S2['MSM'][1])), excess_MSM=ci(ssq(S2['MSM'][1] - S2['BLANK'][1])), excess_REAL=ci(ssq(S2['REAL'][1] - S2['BLANK'][1])))
    sr = float(np.sqrt(max(o['excess_REAL'][0], 0) ** 2)) if o['excess_REAL'][0] > 0 else 0.; lo, hi = o['delta'][1], o['delta'][2]; sih = float(np.sqrt(max(hi, 0)))
    o['word'] = 'SMALLER at moved bare outlines: P3 HAS A BASIS' if lo > 0 else 'LARGER AT BARE OUTLINES: P3 HAS NO BASIS' if hi < 0 else 'ABOUT THE SAME: P3 HAS NO BASIS' if sih <= .5 * sr else "THE SAMPLE CAN'T TELL"
    o['s_real_point'] = sr; o['s_ink_upper'] = sih; return o
def analyse(a):
    out = []; P = lambda *x: (print(*x, flush=True), out.append(' '.join(map(str, x)))); J = dict(code=md5f(os.path.abspath(__file__)), inputs={f: md5f(f) for f in a.npz}, boot=a.boot, cells={})
    for f in a.npz:
        Z = dict(np.load(f, allow_pickle=False)); c = str(Z['cell']); n = len(Z['item']); fit = Z['fit']; J['cells'][c] = C = {}
        P(f'\n=== cell {c}: {n} letters, {len(np.unique(Z["place"]))} places, {len(np.unique(Z["win"]))} windows, scrolls {dict(zip(*np.unique(Z["scroll"], return_counts=True)))}; npz {md5f(f)}')
        P('  REPRODUCTION of fit_paintv (REAL against BLANK, all letters, mean (spread)): compare with data/teach/paintv/fit_' + c + '.log')
        for nm, ok in (('FIT', fit), ('CHECK', ~fit)): m, s = line(Z['REAL'], Z['BLANK'], ok); P(f'    {nm:5s} REAL ' + ''.join(f'{x:+10.3f} ({y:+.2f})' for x, y in zip(m, s))); C[f'repro_{nm}'] = dict(mean=m.tolist(), spread=s.tolist())
        for kind in ('MOVED', 'RANDOM'):
            v = ~np.isnan(Z[kind][:, :, 4]); lo = kind.lower(); t = Z[f'tries_{lo}']; P(f'  {kind}: letters with no place in any of {v.shape[1]} draws: {int((~v.any(1)).sum())}; draws placed {int(v.sum())} of {v.size}; tries median {int(np.median(t[v]))}, max {int(t[v].max()) if v.any() else 0}')
            C[f'noplace_{lo}'] = int((~v.any(1)).sum())
        p = Z['pos_moved']; d = np.hypot(p[..., 0] - Z['yx'][:, None, 0], p[..., 1] - Z['yx'][:, None, 1])[p[..., 0] >= 0]; q = Z['pos_random']; e = np.hypot(q[..., 0] - Z['yx'][:, None, 0], q[..., 1] - Z['yx'][:, None, 1])[q[..., 0] >= 0]
        P(f'  shift of MOVED {np.percentile(d, [0, 50, 100]).round(1).tolist()} px; RANDOM spot from the letter {np.percentile(e, [5, 50, 95]).round(0).tolist()} px (5/50/95 %)')
        nr, nb_, nm_, nx, ns = (Z[k].reshape(-1, 2) for k in ('n_real', 'n_blank', 'n_moved', 'n_random', 'n_msm')); g0 = lambda z: z[z[:, 0] > 0]
        P('  ring pixels used, median (2-8 px, 16-34 px): ' + ', '.join(f'{k} {np.median(g0(z), 0).astype(int).tolist()}' for k, z in (('REAL', nr), ('BLANK', nb_), ('MOVED', nm_), ('RANDOM', nx), ('MSM', ns))))
        P(f'  teacher ink (t >= 64) inside the 2-8 ring at the real letter (its own label fringe), median px {int(np.median(Z["fringe28_real"]))}; other labelled ink within 40 px: REAL {int(np.median(Z["other_ink40_real"]))}, MOVED {int(np.median(Z["ink40_moved"][Z["ink40_moved"] >= 0]))}, RANDOM {int(np.median(Z["ink40_random"][Z["ink40_random"] >= 0]))} (medians)')
        C['lines'] = {}
        for fi in (4, 5, 7):
            P(f'  --- {NAMES[fi]}: mean | sd between letters | spread beyond BLANK (log scale) | Delta = var REAL - var MOVED | s_ink | f = share the bare outlines already show   (95 %, places redrawn, {a.boot} draws)')
            subs = [('all', np.ones(n, bool)), ('FIT', fit), ('CHECK', ~fit)] + [(sc, Z['scroll'] == sc) for sc in np.unique(Z['scroll'])]
            for nm, sel in subs:
                o = compare(Z, sel, fi, a.boot, 7830); C['lines'][f'{NAMES[fi]} | {nm}'] = o
                if o['n'] < 10: P(f'    {nm:10s} n={o["n"]}: too few'); continue
                g = lambda z: f'{z[0]:+.3f} [{z[1]:+.3f}, {z[2]:+.3f}]'
                P(f'    {nm:10s} n={o["n"]} ({o["places"]} places, {o["windows"]} windows, {o["dropped"]} without a control place)')
                P(f'       mean  REAL {o["mean_REAL"][0]:+.3f}  BLANK {o["mean_BLANK"][0]:+.3f}  MOVED {o["mean_MOVED"][0]:+.3f}  RANDOM {o["mean_RANDOM"][0]:+.3f}  MSM {o["mean_MSM"][0]:+.3f}')
                P(f'       sd    REAL {o["sd_REAL"][0]:.3f}  BLANK {o["sd_BLANK"][0]:.3f}  MOVED {o["sd_MOVED"][0]:.3f}  RANDOM {o["sd_RANDOM"][0]:.3f}  MSM {o["sd_MSM"][0]:.3f}')
                P(f'       spread beyond BLANK: REAL {g(o["excess_REAL"])}  MOVED {g(o["excess_MOVED"])}  RANDOM {g(o["excess_RANDOM"])}')
                P(f'       Delta {g(o["delta"])}  s_ink {g(o["s_ink"])}  f {g(o["f"])}  | vs RANDOM: s_ink {g(o["s_ink_random"])}, f {g(o["f_random"])}; var MOVED - var RANDOM {g(o["delta_moved_random"])}')
                if 'msm' in o: P(f'       MSM (real letter\'s own ring pixels, n={o["msm"]["n"]}): spread beyond BLANK {g(o["msm"]["excess_MSM"])} vs REAL {g(o["msm"]["excess_REAL"])}; s_ink {g(o["msm"]["s_ink"])}')
                if fi == 4: P(f'       WORD{" (report-only)" if nm != "all" else ""}: {o["word"]}  (s_real {o["s_real_point"]:.3f}, s_ink upper {o["s_ink_upper"]:.3f}, rule .5 x s_real = {.5 * o["s_real_point"]:.3f})')
        o = compare(Z, np.ones(n, bool), 4, a.boot, 7831, key='win'); C['halo_by_window'] = o; P(f'  halo 2-8, all, WINDOWS redrawn instead of places: Delta {o["delta"][0]:+.3f} [{o["delta"][1]:+.3f}, {o["delta"][2]:+.3f}], s_ink [{o["s_ink"][1]:+.3f}, {o["s_ink"][2]:+.3f}], word {o["word"]}')
    json.dump(J, open(a.out, 'w'), indent=1); open(a.out[:-5] + '.txt', 'w').write('\n'.join(out) + '\n')
if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('cmd', choices=['measure', 'analyse']); a0, rest = p.parse_known_args()
    if a0.cmd == 'measure':
        q = argparse.ArgumentParser(); [q.add_argument(x) for x in ('pack', 'split', 'ink', 'cell', 'out')]; q.add_argument('--limit', type=int, default=700); q.add_argument('--reps', type=int, default=4); measure(q.parse_args(rest))
    else:
        q = argparse.ArgumentParser(); q.add_argument('out'); q.add_argument('npz', nargs='+'); q.add_argument('--boot', type=int, default=2000); analyse(q.parse_args(rest))

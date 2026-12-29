"""
  maps OUT.npz     per-seed outputs (FU5, STEP2) on the 23 big-chunk windows (their 3-seed mean must equal MAPS.npz 90da0a7c on cleared px, else FAULT) and on P4A crops cut with the same masks (A1 6)
  r1maps OUT.npz   FU5 seed-mean logit histograms, bare and letter px, 180 P4A windows
  r1 | n3 | n2 OUT.json MAPS.npz [R1MAPS.npz]     the reads;   selftest"""
import hashlib, json, os, sys, time; H_ = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H_); import numpy as np
from scipy import ndimage as ndi
P = 'LABS/first_painters/data/teach/paris4/prep0211'; RULE = {f'{P}/newink/RULES_R1N3N2_V1.md': '85ca91b579f83d44d87a1d8db51118cb', f'{P}/newink/RULES_R1N3N2_A1.md': 'daae63d9fef904db33af9cf363e9d996'}
md5f = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest(); ME = md5f(os.path.abspath(__file__)); WS, LAG, NCROP, MINW, MINPC, NB, NSC = 448, 96, 4, 10000, 150, 4000, 200; EDG = np.linspace(-12, 12, 4801); MID = (EDG[1:] + EDG[:-1]) / 2
def die(m): sys.exit(f'STOP: {m}')
def logit(p): p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))
# ---------------------------------------------------------------- running the readers
def pick(M, G, okp, names, target=1., n=NCROP):
    """per mask: n crops (window, y, x) from n different windows, share of mask px in G closest to target (ties: first), at least .95 of the mask on okp; 8x subsampled, 64 px grid; labels only"""
    m = M[4::8, 4::8].astype(np.float32).ravel(); out = []; s = []
    for i in range(len(names)):
        for y in range(0, 1024 - WS + 1, 64):
            for x in range(0, 1024 - WS + 1, 64):
                c = np.s_[y // 8:y // 8 + 56, x // 8:x // 8 + 56]; q = float(okp[i][c].ravel() @ m) / m.sum()
                if q >= .95: f = float(G[i][c].ravel() @ m) / m.sum(); s.append((-round(abs(f - target), 6), -i, -y, -x, f))
    used = set()
    for _, i, y, x, f in sorted(s, reverse=True):
        if -i in used: continue
        used.add(-i); out.append((names[-i], -y, -x, f)); 
        if len(out) == n: break
    len(out) == n or die('too few crops'); return out
def maps(out):
    os.path.exists(out) and die('exists'); [md5f(p) == h or die(p) for p, h in RULE.items()]; t0 = time.time(); import bigchunk0211_v2 as BC, audit303_q2 as Q2; FL, RF = BC.FL, BC.RF; FL.pins(); Q2.pins(); import torch; torch.set_num_threads(4)
    W2 = f'{P}/bigchunk/W_STEP2.json'; BC.register_new('STEP2', f'{W2}:d606664030745334fd6d10f773bbb5e2'); px = RF._env()['px']; net = {n: RF.nets(n) for n in ('FU5', 'STEP2')}; one = lambda m, V, st: np.asarray(px.smooth(px.infer(m, V, st, 'cpu')), np.float32)
    J = json.load(open(f'{P}/bigchunk/run1/BIG0211.json')); mp = f'{P}/bigchunk/run1/MAPS.npz'; md5f(mp) == J['maps_npz'] and md5f(mp).startswith('90da0a7c') or die('MAPS.npz'); old = np.load(mp, allow_pickle=False); cl = np.load(f'{FL.D}/CLEARED_0211.npz', allow_pickle=False); cleared = {k: cl[k] for k in cl.files}; meta = json.loads(str(cl['meta']))['windows']; PO = FL.positions(); run = J['windows_run']; len(run) == 23 or die('not 23')
    _, B8 = BC.load_package(f'{P}/bigchunk/PACK_HOSTS8_0211.json:091a49b644d0ca42a1f0317a5cded48e'); import locate0211 as L; MK, WC = L.K.lab(); Js = {}; S, info = {}, {}
    st_ = lambda V, C: px.norm_stats(type('D', (), dict(V=staticmethod(lambda x: V), P=staticmethod(lambda x: C))), ['w'], {})[0]
    for nm in run:
        w = PO[nm]
        if w['cut'] not in Js: Js[w['cut']] = json.load(open(f"{w['cut']}/WINDOWS.json")); Js[('c', w['cut'])] = {}
        V, C, _ = FL.load_window(nm, w, cleared, MK, WC, Js[('c', w['cut'])], Js[w['cut']]); st = st_(V, C); host = any((int(meta[nm]['r0']), int(meta[nm]['c0'])) == (a, b) for a, b, _s in B8.get(meta[nm]['turn'], [])); info[nm] = dict(turn=meta[nm]['turn'], host=host, px=int(C.sum())); S[f'{nm}|C'] = C
        for n in net:
            Y = [one(m, V, st) for m in net[n]]; mean = ((Y[0] + Y[1] + Y[2]) / 3).astype(np.float16); np.array_equal(mean[C], old[f'{nm}__{n}'][C]) or die(f'FAULT: {nm} {n}: the seed mean is not MAPS.npz (worst {np.abs(mean[C].astype(float) - old[f"{nm}__{n}"][C].astype(float)).max():.2e})')
            for j, y in enumerate(Y): S[f'{nm}|{n}|{j}'] = y
        print(nm, 'mean = MAPS.npz', f'{time.time() - t0:.0f} s', flush=True)
    D, W = Q2.data(); MS = np.load(f'{Q2.KIT}/p4/miss_0.npy', mmap_mode='r'); bare, ink, okp = [], [], []; full = lambda n: (lambda T, pp, ms: (px.allow_of(T, pp) & ~ms, (T >= 64) & pp & ~ms, pp & ~ms))(D.T(n), D.P(n), np.unpackbits(np.asarray(MS[W.index(n)]), axis=-1).astype(bool))
    for n in W: b, k, o = full(n); [q.append(u[4::8, 4::8].astype(np.float32)) for q, u in ((bare, b), (ink, k), (okp, o))]
    for nm in run:
        C = S[f'{nm}|C']
        for kind, G, tg in (('bare', bare, 1.), ('ink', ink, .15), ('low', ink, .08), ('high', ink, .30)):
            if kind != 'bare' and info[nm]['host']: continue
            for q, (n, y, x, f) in enumerate(pick(C, G, okp, W, tg)):
                b, k, o = full(n); c = np.s_[y:y + WS, x:x + WS]; A = C & (b[c] if kind == 'bare' else o[c]); V = np.asarray(D.V(n)[(slice(None),) + c]).copy(); Z = C & D.P(n)[c]; V[:, ~Z] = 0; st = st_(V, Z); key = f'{nm}@{kind}{q}'; info[key] = dict(turn=info[nm]['turn'], host=info[nm]['host'], px=int(A.sum()), share=float(f)); S[f'{key}|C'] = A
                for r in (('FU5', 'STEP2') if kind == 'bare' else ('FU5',)):
                    for j, m in enumerate(net[r]): S[f'{key}|{r}|{j}'] = one(m, V, st)
        print(nm, 'P4A crops', f'{time.time() - t0:.0f} s', flush=True)
    np.savez_compressed(out, info=json.dumps(info), code=ME, **S); print('MAPS', out, md5f(out), f'{time.time() - t0:.0f} s')
def r1maps(out):
    os.path.exists(out) and die('exists'); [md5f(p) == h or die(p) for p, h in RULE.items()]; t0 = time.time(); import audit303_q2 as Q2; Q2.pins(); D, W = Q2.data(); import torch, readers_firstlook0211 as RF; torch.set_num_threads(6); px = RF._env()['px']; f = RF.reader('FU5', device='cpu'); MS = np.load(f'{Q2.KIT}/p4/miss_0.npy', mmap_mode='r'); H = np.zeros((180, 2, len(MID)), np.int64)
    for i, n in enumerate(W):
        T, pap = D.T(n), D.P(n); ms = np.unpackbits(np.asarray(MS[i]), axis=-1).astype(bool); z = logit(np.asarray(f(np.asarray(D.V(n)), px.norm_stats(D, [n])[0])))
        for k, m in enumerate((px.allow_of(T, pap) & ~ms, (T >= 64) & pap & ~ms)): H[i, k] = np.histogram(np.clip(z[m], -11.99, 11.99), EDG)[0]
        i % 20 == 19 and print(i + 1, f'{time.time() - t0:.0f} s', flush=True)
    np.savez_compressed(out, H=H, code=ME); print('R1MAPS', out, md5f(out))
# ---------------------------------------------------------------- R1
def fit(h):
    """h (2, bins): counts of bare / letter px per logit; -> (b, T) minimising the px-count log loss of sigmoid((z + b) / T)"""
    from scipy.optimize import minimize
    L = lambda q: float((h[0] * np.logaddexp(0, (MID + q[0]) / np.exp(q[1])) + h[1] * np.logaddexp(0, -(MID + q[0]) / np.exp(q[1]))).sum() / h.sum()); r = min((minimize(L, s, method='Nelder-Mead', options=dict(xatol=1e-5, fatol=1e-10, maxiter=4000)) for s in ((0., 0.), (-3., 0.), (-3., 1.))), key=lambda r: r.fun); return float(r.x[0]), float(np.exp(r.x[1])), L((0., 0.)), float(r.fun)
def r1(out, mf, rf):
    Z = np.load(rf, allow_pickle=False); M = np.load(mf, allow_pickle=False); str(Z['code']) == ME == str(M['code']) or die('other code'); H = Z['H']; b, T, l0, l1 = fit(H[1::2].sum(0)); e = H[0::2].sum(0); up = MID > -b; info = json.loads(str(M['info'])); R = dict(b=b, T=T, loss_before=l0, loss_after=l1, odd_ink_share=float(H[1::2].sum(0)[1].sum() / H[1::2].sum()))
    print(f'R1 (calibration only, no word): fitted on the 90 odd P4A windows: bias {b:+.3f}, temperature {T:.3f}; same as moving the line from p = .5 to p = {1 / (1 + np.exp(b)):.4f}. Log loss {l0:.4f} -> {l1:.4f}. Order of px unchanged: every rank-based read is equal.')
    for k, m in (('before', MID > 0), ('after', up)): R[k] = dict(bare_called=float(e[0][m].sum() / e[0].sum()), letters_called=float(e[1][m].sum() / e[1].sum()))
    a0, a1 = np.cumsum(e[0][::-1])[::-1] / e[0].sum(), np.cumsum(e[1][::-1])[::-1] / e[1].sum(); R['auc_even'] = float((e[1] * (np.cumsum(e[0]) - e[0] / 2)).sum() / e[0].sum() / e[1].sum()); R['bare_when_half_letters'] = float(a0[np.searchsorted(-a1, -.5)])
    for k in ('before', 'after'): print(f'  even P4A windows, {k}: bare px called ink {R[k]["bare_called"]:.4f}; letter px called ink {R[k]["letters_called"]:.4f}')
    print(f'  beside: AUC letter px over bare px, pooled {R["auc_even"]:.4f}; at the line that keeps half the letter px, bare px called {R["bare_when_half_letters"]:.4f}')
    for n in ('FU5', 'STEP2'):
        z = np.concatenate([logit(sum(M[f'{w}|{n}|{j}'] for j in range(3)) / 3)[M[f'{w}|C']] for w in info if '@' not in w]); R[n] = dict(before=float((z >= 0).mean()), after=float((z >= -b).mean()), px=len(z)); print(f'  0211 cleared px, {n}{" (beside: FU5 calibration applied to STEP2)" if n == "STEP2" else ""}: called ink {R[n]["before"]:.4f} -> {R[n]["after"]:.4f} ({len(z)} px; no letters known there)')
    json.dump(dict(R, code=ME), open(out, 'w'), indent=1)
# ---------------------------------------------------------------- N3
def top(v, f): k = max(1, int(round(f * len(v)))); m = np.zeros(len(v), bool); m[np.argsort(-v, kind='stable')[:k]] = True; return m
def agree(Y, C, f): t = [top(y[C], f) for y in Y]; return float(np.mean([(t[a] & t[b]).sum() / t[a].sum() for a, b in ((0, 1), (0, 2), (1, 2))]) / f)
def shifted(Y, C, f, rng):
    r = []
    for a, b in ((0, 1), (0, 2), (1, 2)):
        for _ in range(50):
            d = rng.integers(64, WS - 63, 2) * np.array([rng.integers(0, 2), 1])[rng.permutation(2)]; X = C & np.roll(C, d, (0, 1))
            if X.sum() >= 2000: break
        else: return None
        u, v = top(Y[a][X], f), top(np.roll(Y[b], d, (0, 1))[X], f); r.append((u & v).sum() / u.sum() / f)
    return float(np.mean(r))
def wmean(v, w): return float((np.asarray(v) * w).sum() / np.sum(w))
def boot(fn, T, seed=2914):
    """95 % interval over turns: fn(list of item indices)"""
    u = sorted(set(T)); ix = {t: [i for i, q in enumerate(T) if q == t] for t in u}; g = np.random.default_rng(seed); B = [fn(sum((ix[u[k]] for k in g.integers(0, len(u), len(u))), [])) for _ in range(NB)]; return [float(q) for q in np.nanpercentile(B, [2.5, 97.5])]
def n3(out, mf):
    M = np.load(mf, allow_pickle=False); str(M['code']) == ME or die('other code'); info = json.loads(str(M['info'])); W = [w for w in info if '@' not in w and info[w]['px'] >= MINW]; T = [info[w]['turn'] for w in W]; w8 = np.array([info[w]['px'] for w in W], float); R = dict(windows=len(W), turns=len(set(T)), px=int(w8.sum())); g = lambda k, n: [M[f'{k}|{n}|{j}'] for j in range(3)]
    print(f'N3: do the 3 seeds pick the same spots? {len(W)} windows of 23 (>= {MINW} cleared px), {len(set(T))} turns, {int(w8.sum())} px. A = overlap of the top sets / overlap expected by chance (1 = chance)')
    for f in (.05, .02):
        A = {n: np.array([agree(g(w, n), M[f'{w}|C'], f) for w in W]) for n in ('STEP2', 'FU5')}; Q = {n: np.array([np.mean([agree(g(f'{w}@bare{q}', n), M[f'{w}@bare{q}|C'], f) for q in range(NCROP)]) for w in W]) for n in ('STEP2', 'FU5')}
        rng = np.random.default_rng(2913); X = {w: [shifted(g(w, 'STEP2'), M[f'{w}|C'], f, rng) for _ in range(200)] for w in W}; good = [i for i, w in enumerate(W) if None not in X[w]]; null = np.array([wmean([X[W[i]][d] for i in good], w8[good]) for d in range(200)]); n1 = float(np.percentile(null, 97.5))
        a = wmean(A['STEP2'], w8); ag = wmean(A['STEP2'][good], w8[good]); d = wmean(A['STEP2'] - Q['FU5'], w8); ci = boot(lambda i: wmean((A['STEP2'] - Q['FU5'])[i], w8[i]), T); ca = boot(lambda i: wmean(A['STEP2'][i], w8[i]), T)
        wd = 'THE SEEDS DO NOT AGREE: the top spots are noise' if ag <= n1 else 'THE SEEDS AGREE MORE THAN ON BARE PAPYRUS: worth a better test (not a sign of ink by itself)' if ci[0] > 0 else 'THE SEEDS AGREE NO MORE THAN ON BARE PAPYRUS: not a sign of ink'
        print(f'  top {f:.0%}{"" if f == .05 else " (beside, no word)"}: STEP2 on 0211 A = {a:.2f} [{ca[0]:.2f}, {ca[1]:.2f}]; null 1 (shifted, {len(good)} windows) mean {null.mean():.2f}, 97.5 % {n1:.2f} (STEP2 there {ag:.2f}); null 2, FU5 on bare P4A {wmean(Q["FU5"], w8):.2f}; difference {d:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]' + (f' -> {wd}' if f == .05 else ''))
        print(f'     beside: FU5 on 0211 {wmean(A["FU5"], w8):.2f}; STEP2 on bare P4A {wmean(Q["STEP2"], w8):.2f}'); R[str(f)] = dict(A=a, ci=ca, null1=dict(mean=float(null.mean()), p975=n1, windows=len(good), A_there=ag), null2=wmean(Q['FU5'], w8), diff=d, diff_ci=ci, fu5_0211=wmean(A['FU5'], w8), step2_p4a=wmean(Q['STEP2'], w8), word=wd if f == .05 else '')
    json.dump(dict(R, code=ME), open(out, 'w'), indent=1)
# ---------------------------------------------------------------- N2
def pieces(y, C, f):
    """top f of y on C -> (sum area x elongation, sum area) over 8-connected pieces >= MINPC px; elongation = area / (4 x mean distance to the edge)^2"""
    m = np.zeros(C.shape, bool); m[C] = top(y[C], f); lab, n = ndi.label(m, np.ones((3, 3), int)); a = np.bincount(lab.ravel(), minlength=n + 1).astype(float); e = np.bincount(lab.ravel(), weights=ndi.distance_transform_edt(np.pad(m, 1))[1:-1, 1:-1].ravel(), minlength=n + 1) / np.maximum(a, 1); k = a >= MINPC; k[0] = False; return float((a[k] * a[k] / (4 * e[k]) ** 2).sum()), float(a[k].sum())
def ratio(p, i=None): p = np.asarray(p, float); p = p if i is None else p[i]; return float(p[:, 0].sum() / p[:, 1].sum()) if p[:, 1].sum() else float('nan')
def spectrum(y, C):
    """amplitude of a Gaussian field with the rank-normalised map's autocovariance on C (lags to 96 px, Hann taper), 1024 grid"""
    from scipy.special import ndtri; v = np.zeros(C.shape); r = np.empty(C.sum()); r[np.argsort(y[C], kind='stable')] = np.arange(len(r)); v[C] = ndtri((r + .5) / len(r)); F = lambda u: np.fft.rfft2(u, (1024, 1024)); ac = lambda u: np.fft.irfft2(np.abs(F(u)) ** 2, (1024, 1024)); d = ac(C.astype(float)); c = np.where(d > 50, ac(v) / np.maximum(d, 1), 0.); h = np.minimum(np.arange(1024), 1024 - np.arange(1024)); t = np.where(h <= LAG, .5 * (1 + np.cos(np.pi * h / (LAG + 1))), 0.); return np.sqrt(np.maximum(np.fft.rfft2(c * t[:, None] * t[None]).real, 0))
def draws(Y, Cs, f, seed): A = [spectrum(y, c) for y, c in zip(Y, Cs)]; g = np.random.default_rng(seed); return np.array([ratio([pieces(np.fft.irfft2(a * np.fft.rfft2(g.normal(size=(1024, 1024))), (1024, 1024))[:WS, :WS], c, f) for a, c in zip(A, Cs)]) for _ in range(NSC)])
def n2(out, mf):
    M = np.load(mf, allow_pickle=False); str(M['code']) == ME or die('other code'); info = json.loads(str(M['info'])); mean = lambda k, n: sum(M[f'{k}|{n}|{j}'] for j in range(3)) / 3; al = [w for w in info if '@' not in w and info[w]['px'] >= MINW]; W = [w for w in al if not info[w]['host']]; T = [info[w]['turn'] for w in W]; R = dict(windows=len(W), turns=len(set(T)), px=sum(info[w]['px'] for w in W))
    print(f'N2: are STEP 2\'s strongest spots stroke-like? {len(W)} non-host windows (>= {MINW} cleared px), {len(set(T))} turns, {R["px"]} px. S = area-weighted length / width of pieces >= {MINPC} px')
    ck = [f'{w}@ink{q}' for w in W for q in range(NCROP)]; cy, cc = [mean(k, 'FU5') for k in ck], [M[f'{k}|C'] for k in ck]; s = ratio([pieces(y, c, .05) for y, c in zip(cy, cc)]); nl = draws(cy, cc, .05, 2915); ok = bool(s > np.percentile(nl, 97.5)); R['control'] = dict(S=s, null_mean=float(nl.mean()), p975=float(np.percentile(nl, 97.5)), passed=ok, letter_share=float(np.mean([info[k]['share'] for k in ck])))
    print(f'  POSITIVE CONTROL, FU5 on P4A letters under the same masks ({len(ck)} crops, letter share {R["control"]["letter_share"]:.2f}): S = {s:.2f}; scrambled mean {nl.mean():.2f}, 97.5 % {R["control"]["p975"]:.2f} -> ' + ('PASS: N2 is read' if ok else 'FAIL: N2 IS NOT READ (strokes do not show under these masks even where ink is known)'))
    for kd in ('low', 'high'):      # the judge 08:36: 8 % and 30 % beside, only 15 % decides
        kk = [f'{w}@{kd}{q}' for w in W for q in range(NCROP)]; yy, zz = [mean(k, 'FU5') for k in kk], [M[f'{k}|C'] for k in kk]; s_ = ratio([pieces(y, c, .05) for y, c in zip(yy, zz)]); n_ = draws(yy, zz, .05, 2917); R[f'control_{kd}'] = dict(S=s_, null_mean=float(n_.mean()), p975=float(np.percentile(n_, 97.5)), letter_share=float(np.mean([info[k]['share'] for k in kk])))
        print(f'     beside (does not decide), letter share {R[f"control_{kd}"]["letter_share"]:.2f}: S = {s_:.2f}; scrambled mean {n_.mean():.2f}, 97.5 % {np.percentile(n_, 97.5):.2f}')
    if ok:
        for f in (.05, .02):
            C = [M[f'{w}|C'] for w in W]; Y = [mean(w, 'STEP2') for w in W]; p = np.array([pieces(y, c, f) for y, c in zip(Y, C)]); nl = draws(Y, C, f, 2916); hi = float(np.percentile(nl, 97.5)); fu = np.array([pieces(mean(w, 'FU5'), c, f) for w, c in zip(W, C)]); ba = np.array([np.sum([pieces(mean(f'{w}@bare{q}', 'STEP2'), M[f'{w}@bare{q}|C'], f) for q in range(NCROP)], 0) for w in W])
            c1, c2 = (boot(lambda i: ratio(p, i) - ratio(q, i), T) for q in (fu, ba)); st = ratio(p) > hi and c1[0] > 0 and c2[0] > 0; wd = 'STROKE-LIKE: worth a better test (not evidence of ink)' if st else 'NOT SHOWN STROKE-LIKE'; tu = ratio([pieces(np.rot90(y), c & np.rot90(c), f) for y, c in zip(Y, C)]); t0 = ratio([pieces(y, c & np.rot90(c), f) for y, c in zip(Y, C)])
            print(f'  top {f:.0%}{"" if f == .05 else " (beside, no word)"}: STEP2 S = {ratio(p):.2f}; scrambled mean {nl.mean():.2f}, 97.5 % {hi:.2f}; minus FU5 same px ({ratio(fu):.2f}) {ratio(p) - ratio(fu):+.2f} [{c1[0]:+.2f}, {c1[1]:+.2f}]; minus STEP2 on bare P4A ({ratio(ba):.2f}) {ratio(p) - ratio(ba):+.2f} [{c2[0]:+.2f}, {c2[1]:+.2f}]' + (f' -> {wd}' if f == .05 else '')); print(f'     beside: turned 90 degrees {tu:.2f} against {t0:.2f} on the same px')
            hw = [w for w in al if info[w]['host']]; hs = ratio([pieces(mean(w, 'STEP2'), M[f'{w}|C'], f) for w in hw]) if hw else float('nan'); print(f'     beside: the {len(hw)} host windows {hs:.2f}'); R[str(f)] = dict(S=ratio(p), scr_mean=float(nl.mean()), scr_p975=hi, fu5=ratio(fu), d_fu5=c1, p4a=ratio(ba), d_p4a=c2, turned=tu, same_px=t0, hosts=hs, word=wd if f == .05 else '')
    json.dump(dict(R, code=ME), open(out, 'w'), indent=1)
def selftest():
    g = np.random.default_rng(1); ok = []; sm = lambda s: ndi.gaussian_filter(g.normal(size=(WS, WS)), s) * s * 3.5; C = np.zeros((WS, WS), bool); C[40:400, 60:180] = True; C[200:300, 60:420] = True
    z = g.normal(1, 1, 200000); y = g.random(200000) < 1 / (1 + np.exp(-(z - 2) / .5)); h = np.array([np.histogram(z[~y], EDG)[0], np.histogram(z[y], EDG)[0]]); b, T, *_ = fit(h); ok.append(abs(b + 2) < .05 and abs(T - .5) < .03); print(f'fit: bias {b:.3f} (true -2), temperature {T:.3f} (true .5)', ok[-1])
    com = sm(6); same = [com + .3 * sm(6) for _ in range(3)]; ind = [sm(6) for _ in range(3)]; r = np.random.default_rng(2); nu = np.array([shifted(same, C, .05, r) for _ in range(100)]); a, i = agree(same, C, .05), agree(ind, C, .05); ok.append(a > 5 and a > np.percentile(nu, 97.5) and .4 < nu.mean() < 1.8 and i < 3); print(f'agreement: planted {a:.2f}, independent {i:.2f}, shifted null mean {nu.mean():.2f}, 97.5 % {np.percentile(nu, 97.5):.2f}', ok[-1])
    q = np.zeros((WS, WS)); q[100:110, 100:200] = 1; e = pieces(q, np.ones((WS, WS), bool), 1000 / WS ** 2); yy, xx = np.ogrid[:WS, :WS]; o = ((yy - 200) ** 2 + (xx - 200) ** 2 <= 900).astype(float); d = pieces(o, np.ones((WS, WS), bool), o.mean()); ok.append(7 < e[0] / e[1] < 11 and 1.5 < d[0] / d[1] < 2); print(f'elongation: 10 x 100 strip {e[0] / e[1]:.2f}, disc {d[0] / d[1]:.2f}', ok[-1])
    Cs = [C] * 12; plain = [sm(6) for _ in range(12)]; st = []
    for _ in range(12):
        u = np.zeros((WS, WS))
        for _k in range(14): a0, c0, th = g.integers(40, 400), g.integers(60, 420), g.random() * np.pi; t = np.linspace(-45, 45, 200); u[np.clip((a0 + t * np.sin(th)).astype(int), 0, WS - 1), np.clip((c0 + t * np.cos(th)).astype(int), 0, WS - 1)] = 1
        st.append(3 * (ndi.distance_transform_edt(u == 0) <= 4) + .3 * sm(6))
    for k, Y, want in (('grain only', plain, False), ('planted strokes', st, True)): s = ratio([pieces(y_, c, .05) for y_, c in zip(Y, Cs)]); n_ = draws(Y, Cs, .05, 3); p_ = float((n_ >= s).mean()); ok.append((s > np.percentile(n_, 97.5)) == want and (want or p_ < .975 + .02)); print(f'{k}: S {s:.2f}, scrambled {n_.mean():.2f}, 97.5 % {np.percentile(n_, 97.5):.2f}, share of draws above {p_:.2f}', ok[-1], flush=True)
    print('SELFTEST', 'PASS' if all(ok) else 'FAIL'); return all(ok)
if __name__ == '__main__':
    v = sys.argv[1:]
    if v == ['selftest']: sys.exit(0 if selftest() else 1)
    fs = dict(maps=(maps, 1), r1maps=(r1maps, 1), r1=(r1, 3), n3=(n3, 2), n2=(n2, 2)); v and v[0] in fs and len(v) == 1 + fs[v[0]][1] or sys.exit(__doc__); v[0] in ('r1', 'n3', 'n2') and os.path.exists(v[1]) and die('read once already'); fs[v[0]][0](*v[1:])

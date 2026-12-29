"""ARM MR (DRAFT, unfiled; the lead 10:58 after (iii)'s NO DIFFERENCE and lab realism's box-in-depth finding): train3arms3.py 799cf3cf with ONE more mode, MR (file train3arms4.py). MM and every other mode are unchanged.
 MR  SMOOTH REAL-LEVEL RISE: MX's letters, places, strengths, swap partners and random streams, unchanged; only how a letter goes onto its host changes. Inside the letter's mask m, for d = 0..5:
     x'[s+d] = x[s+d] + k P_R[d] (mean over m of x[s+d] + BETA_R (x[s+d] - G x[s+d])),  G = Gaussian sigma 1.2 px in the layer.
     the test rulesc07411: the profile must pass gate (c) against real ink's own measured profile R_W (lab bench, round(s) -2..+6); else P_R = R_W with OFF_R = -2. BETA_R = 0 (purely additive). WRITTEN IN (18 Dec): P_R = R_W (RW.npz ad299587, |r| > .02 window, offsets -3..+8), OFF_R = -3; layers outside 0..16 are skipped. Replaced draft profile: P_R = R_Z (TR2 (i)'s s+1..s+4 rise, RZ.npz 2314233e) blurred in depth by [1, 2, 1] / 4 over s+0..s+5 (OFF_R 0), total kept: .0321 .1002 .1233 .0786 .0276 .0042. No box: it starts at s+0 and fades by s+5.
     The flat term is (142)'s ADD form (the host's own mean brightness in the letter at that layer), so the rise is real-level and smooth in the plane. BETA_R is the share of the host's own fine detail raised with it: 0 is pure ADD. If gate 2 (h at s+1..s+4 vs real 1.079) is ruled in, BETA_R is fitted once like MM-beta's BETA.
     s = EDIT-FREE's surface rule (s_ef = bridge_ef's rule: outline K, window canvas + 28 px, 6..20 px ring on blank-labelled px, no widening, ring < 200 px -> not painted), per (149) 7d1dace7 section 2 after the height() bridge failed (BRIDGE_S.txt); bridge_ef2.py runs this very function on TPLANT's hosts. k = MX's letter strength / KREF_R (fitted once, gate 1's weighting). Outside m the host is unchanged, byte for byte. Rounded and clipped as MX.
"""
import argparse, json, os, sys, time; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); from scipy import ndimage as ndi; import cv2, numpy as np, train3mix as X; L, T3, G, A, C = X.L, X.T3, X.G, X.A, X.C; M, stem3 = T3.M, T3.stem3; MAXD, SIG, SHAM, SHARE = 6., 2., 200, .40; ZZ = np.arange(17.)
def height(B):
    """depth of the writing interface per px: each layer smoothed by SIG px; the steepest change across layers on the side where the crop is darker outside (top 3 steps weighted), as paint_surface.py's EDGE; the map smoothed by SIG px once more"""
    hs = np.stack([cv2.GaussianBlur(np.asarray(x, np.float32), (0, 0), SIG) for x in B]); gr = np.diff(hs, axis=0); G = np.clip(gr if hs[:3].mean() < hs[-3:].mean() else -gr, 0, None); G = G * (G >= np.partition(G, -3, axis=0)[-3]); z = (G * (ZZ[:-1, None, None] + .5)).sum(0) / G.sum(0).clip(1e-6); return cv2.GaussianBlur(z.astype(np.float32), (0, 0), SIG)
def warp(E, h, m):
    """each px of E inside m moved in depth by h - mean(h over m), at most MAXD layers, linear, nothing beyond the 17 layers"""
    ys, xs = np.nonzero(m)
    if not len(ys): return E
    d = np.clip(h[ys, xs] - h[ys, xs].mean(), -MAXD, MAXD); c = E[:, ys, xs].astype(np.float64); zs = ZZ[:, None] - d[None]; i0 = np.floor(zs).astype(int); fr = zs - i0; n = np.arange(len(ys))[None]
    g = lambda k: np.where((k >= 0) & (k < 17), c[np.clip(k, 0, 16), np.broadcast_to(n, k.shape)], 0.); O = E.astype(np.float64).copy(); O[:, ys, xs] = g(i0) * (1 - fr) + g(i0 + 1) * fr; return O
def sham_at(s, w, ty, tx, key):
    """top-left corner of a 160 px piece of the same window, 200 px or more away, inside it"""
    r = np.random.default_rng([6161, *(int(q) + 1000 for q in key), ty, tx]); hw = s.v[w].shape[-1]
    for _ in range(200):
        y, x = (int(q) for q in r.integers(0, hw - 160 + 1, 2))
        if max(abs(y - ty), abs(x - tx)) >= SHAM: return y, x
    raise AssertionError('no sham place')
MODE = 'X'; LOG = None; R_Z = (.12830908, .14404386, .0769363, .01663337); KREF = None; BETA = None; P_R = (0.018293874164623025, 0.020549799831306226, 0.009577660218926809, 0.047882025446150056, 0.12830908459749923, 0.144043863441351, 0.07693629958818526, 0.01663336502052304, -0.012174643478778946, -0.024108503100826684, -0.03391058037971584, -0.009040509908558425); OFF_R = -3;      # R_W, lab bench RW.npz ad299587 (rw.py 2d729a42), offsets -3..+8 from round(s); the [1,2,1] blur of R_Z failed gate (c) against it (s+0 .0321 vs .0479; s+1 .1002 vs .1283)
KREF_R = 21.76462847309013; BETA_R = 0.      # KREF_R fitted 18 Dec 11:50 by gate_mr.py ebee9045 --fit on seed 511, 300 pairs, cell 0B (MR_FIT_511.json). MR's constants: (147) 40c07411 rules a purely ADDITIVE rise (BETA_R 0); P_R / OFF_R become lab bench's R_W at round(s) + OFF_R .. (pinned) if the blur fails gate (c); KREF_R written in before filing
def surface_ef(prof):
    """EDIT-FREE's surface rule (lab bench efree.surface, re-implemented; bridge_ef.py reproduces TPLANT's stored s exactly on 200 / 200 hosts): the layer step of steepest |rise| of the profile smoothed over layers, sub-layer by a parabola, + .5"""
    v = ndi.gaussian_filter1d(np.asarray(prof, float), 1.0); g = np.diff(v); k = int(np.clip(np.argmax(np.abs(g)), 1, len(g) - 2)); a, b, c = g[k - 1:k + 2]; den = a - 2 * b + c
    return k + .5 + (.5 * (a - c) / den if abs(den) > 1e-9 else 0.)
def s_ef(V, ok, p, k):
    """EDIT-FREE's ring rule, the SAME code as bridge_ef.s_ef (tx2.geom / estimate's ring): canvas = outline k at window position p + 28 px, clipped to the window; d = L2 distance from k;
    ring = 6 <= d <= 20 px and ok; profile = the ring's mean CT per layer; s = surface_ef(profile). A ring under 200 px (tx2's MINRING) -> None: the view is not painted (counted). No widening.
    ok = the window's blank label (pool label 0 = px.allow_of(t, pap) = tx2.okring's ok without an own letter; equality shown on the fold-0 windows by bridge_ef2.py). -> (s or None, ring px)"""
    H = V.shape[1]; y0, x0 = max(0, p[0] - 28), max(0, p[1] - 28); y1, x1 = min(H, p[0] + k.shape[0] + 28), min(H, p[1] + k.shape[1] + 28); Kc = np.zeros((y1 - y0, x1 - x0), bool)
    Kc[p[0] - y0:p[0] - y0 + k.shape[0], p[1] - x0:p[1] - x0 + k.shape[1]] = k; d = cv2.distanceTransform((~Kc).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    ring = (d >= 6) & (d <= 20) & ok[y0:y1, x0:x1]; n = int(ring.sum())
    if n < 200: return None, n
    return surface_ef(np.asarray(V[:, y0:y1, x0:x1], np.float64)[:, ring].mean(1)), n
def _mv(a, dy, dx, fill): o = np.full_like(a, fill); h, w = a.shape[-2:]; o[..., max(dy, 0):h + min(dy, 0), max(dx, 0):w + min(dx, 0)] = a[..., max(-dy, 0):h - max(dy, 0), max(-dx, 0):w - max(dx, 0)]; return o      # = run()'s moved, byte for byte
def pk_of(Kt, ty, tx):
    """an outline given on the 160 px tile at (ty, tx) -> (window position p of its bounding box, the outline cropped to that box)"""
    ys, xs = np.nonzero(Kt)
    if not len(ys): return None, None
    return (ty + int(ys.min()), tx + int(xs.min())), Kt[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
def mr_s(s, w, ty, tx, i, key):
    """MR's two surfaces for one pair (rounded layers, -1 = not painted) and ring sizes: view a = letter i's outline K at its own place; view b = partner j's outline moved by (dy, dx), as kb in run()"""
    j, dy, dx = (int(q) for q in key); V = s.v[w]; ok = np.asarray(s.lab[w]) == 0; out = []
    for Kt in (np.asarray(s.ink_.lab[i]) == 1, _mv(np.asarray(s.ink_.lab[j]) == 1, dy, dx, False)):
        p, k = pk_of(Kt, ty, tx); r = s_ef(V, ok, p, k) if p is not None else (None, 0); out.append((int(np.rint(r[0])) if r[0] is not None else -1, r[1]))
    return out
def mr(B, E, m, s_):
    """MR's change for one view: k P_R[d] (host mean in m + BETA_R fine detail, BETA_R = 0) at s_ + OFF_R + d inside m, s_ = mr_s's rounded EDIT-FREE surface (-1: not painted); layers outside the volume skipped ((150))"""
    O = np.zeros(B.shape, np.float64)
    if not m.any() or s_ < 0: return O
    Bf = B.astype(np.float64); k = float(np.asarray(E, np.float64)[:, m].sum(0).mean()) / KREF_R
    for d, p in enumerate(P_R):
        z = s_ + OFF_R + d
        if 0 <= z < 17: g = cv2.GaussianBlur(Bf[z], (0, 0), 1.2); O[z][m] = (k * p * (Bf[z][m].mean() + BETA_R * (Bf[z] - g)))[m]
    return O
#      # KREF: MX's MEAN letter-mean summed change over gate_mm.py's sample; BETA: (145)'s fit; both written in before filing
def mm(B, E, m):
    """MM's change for one view: the host's layers s+1..s+4 times k R_Z inside m (float64, added to B as MX's E is)"""
    O = np.zeros(B.shape, np.float64)
    if not m.any(): return O
    Bf = B.astype(np.float64); s_ = int(np.rint(height(B)[m].mean())); k = float(np.asarray(E, np.float64)[:, m].sum(0).mean()) / KREF
    for d, r in enumerate(R_Z, 1):
        if 0 <= s_ + d < 17: g = cv2.GaussianBlur(Bf[s_ + d], (0, 0), 1.2); O[s_ + d][m] = (k * r * (g + BETA * (Bf[s_ + d] - g)))[m]
    return O
def put2(s, B, i, e, ma, Eb, mb, w, ty, tx, key):
    """-> the two views, uint8. MODE X = MX's own lines, byte for byte. LOG (gates only) gets what was put in"""
    bmn = MODE == 'MN' and np.random.default_rng([6262, i, *(int(q) + 1000 for q in key), ty, tx]).random() < SHARE      # MN outside its common-field pairs renders exactly as MX (gate (a) of (120) 2)
    if MODE == 'X' or MODE == 'MN' and not bmn:
        o = s.ink_.crop(B, i, e), np.clip(np.rint(B.astype(np.float32) + Eb), 0, 255).astype(np.uint8)
        if LOG is not None: Ea = np.zeros(B.shape); Ea[:, ma] = e; h = height(B); LOG.append(dict(B=np.asarray(B), Ea=Ea, Eb=np.asarray(Eb, float), ma=ma, mb=mb, K=s.ink_.lab[i] == 1, h=h, hs=None, b=False, w=s.w[w], **dict(zip(('s', 'na', 'sb', 'nb'), (v for x in mr_s(s, w, ty, tx, i, key) for v in x)))))      # MR's surfaces for this pair (gates only: MR's fit renders MX's draws)
        return o
    Ea = np.zeros(B.shape, np.float64); Ea[:, ma] = e; Eb = Eb.astype(np.float64); h = hs = height(B)
    if MODE in ('MM', 'MR'):
        if MODE == 'MM' and not (KREF and BETA is not None): raise AssertionError('MM: KREF / BETA not set')
        if MODE == 'MR' and not (KREF_R and BETA_R is not None): raise AssertionError('MR: KREF_R / BETA_R not set')
        if MODE == 'MM': Ea, Eb = mm(B, Ea, ma), mm(B, Eb, mb); sa_, sb_ = (int(np.rint(h[x].mean())) if x.any() else -1 for x in (ma, mb)); na_ = nb_ = None
        else: (sa_, na_), (sb_, nb_) = mr_s(s, w, ty, tx, i, key); Ea, Eb = mr(B, Ea, ma, sa_), mr(B, Eb, mb, sb_)
        if LOG is not None: LOG.append(dict(B=np.asarray(B), Ea=Ea, Eb=Eb, ma=ma, mb=mb, K=s.ink_.lab[i] == 1, h=h, hs=None, b=False, w=s.w[w], s=sa_, sb=sb_, na=na_, nb=nb_))
        q = lambda E: np.clip(np.rint(B.astype(np.float64) + E), 0, 255).astype(np.uint8); return q(Ea), q(Eb)
    if MODE == 'MH': y, x = sham_at(s, w, ty, tx, (i, *key)); hs = height(s.v[w][:, y:y + 160, x:x + 160])
    if MODE != 'MN': Ea, Eb = warp(Ea, hs, ma), warp(Eb, hs, mb)
    b = MODE in ('MF', 'MN') and np.random.default_rng([6262, i, *(int(q) + 1000 for q in key), ty, tx]).random() < SHARE
    if b:                                                                                     # the common field, exact in whole grey levels: each view gets the other letter's summed change over the layers, spread evenly over the 17 layers (the remainder on randomly ranked layers per px)
        Ia, Ib = np.rint(Ea), np.rint(Eb); rk = np.random.default_rng([6363, i, *(int(q) + 1000 for q in key), ty, tx]).random(B.shape)
        def sp(Sm, P):
            """Sm (whole grey levels per px) over the 17 layers in proportion to the profile P (sums to 1): floors, then the remainder one level at a time to the layers with the largest fractions (ties by rk); exact per px"""
            a_ = np.abs(Sm)[None] * P[:, None, None]; fl = np.floor(a_); r = (np.abs(Sm) - fl.sum(0)).astype(int); o = np.argsort(-((a_ - fl) + 1e-6 * rk), axis=0).argsort(0); return np.sign(Sm)[None] * (fl + (o < r[None]))
        prof = lambda I, m: (lambda p: p / p.sum() if p.sum() > 0 else np.full(17, 1 / 17))(np.abs(I[:, m]).mean(1) if m.any() else np.ones(17))
        Ea, Eb = Ia + sp(Ib.sum(0).astype(int), prof(Ib, mb)), Ib + sp(Ia.sum(0).astype(int), prof(Ia, ma))
    if LOG is not None: LOG.append(dict(B=np.asarray(B), Ea=Ea, Eb=Eb, ma=ma, mb=mb, K=s.ink_.lab[i] == 1, h=h, hs=hs, b=b, w=s.w[w]))
    q = lambda E: np.clip(np.rint(B.astype(np.float64) + E), 0, 255).astype(np.uint8); return q(Ea), q(Eb)
def swapped(p, ink, px, seed):
    MIN = L.MIN
# --- learn3d.py 93c5c886's swap, copied by script; one line changed, marked ARMS
    un = lambda q, i: np.unpackbits(q[i]).reshape(160, 160).astype(bool); ids = ink.I[:, 2]; z = np.linspace(-1, 1, px.NL, dtype=np.float32)[:, None, None]; n = px.TR
    def moved(a, dy, dx, fill): o = np.full_like(a, fill); h, w = a.shape[-2:]; o[..., max(dy, 0):h + min(dy, 0), max(dx, 0):w + min(dx, 0)] = a[..., max(-dy, 0):h - max(dy, 0), max(-dx, 0):w - max(dx, 0)]; return o
    class Swap(type(p)):
        def duo(s, r):
            """-> crop with A, crop with B, labels of the first, labels of the second, bare crop, (window, class)"""
            for _ in range(400):
                i, e, _, _ = ink.use(r, False, px.CMIX); h = ink.I[i]; w = s.ix[ink.w[i]]; ty, tx = int(h[7]), int(h[8]); t = ink.lab[i]; ma = un(ink.M, i); box = s.lab[w][ty:ty + 160, tx:tx + 160]; blank = np.where(t == 255, box == 0, t == 0) | (t == 1)
                for _ in range(6):
                    j, f, _, _ = ink.use(r, False, px.CMIX)
                    if ids[j] == ids[i] or ink.sc[j] != ink.sc[i]: continue
                    dy, dx = (int(q) for q in r.integers(-40, 41, 2)); mb0 = un(ink.M, j); kb = moved(ink.lab[j] == 1, dy, dx, False); mb = moved(mb0, dy, dx, False); ea, eb = (t == 1) & ~mb, kb & ~ma & blank
                    if ea.sum() < 2 * MIN or eb.sum() < 2 * MIN: continue
                    lab = np.full(s.lab[w].shape, 255, np.uint8); q = lab[ty:ty + 160, tx:tx + 160]; q[ea] = 1; q[eb] = 0; pick = np.flatnonzero(ea if r.random() < .5 else eb); a = np.array(divmod(int(pick[r.integers(len(pick))]), 160)) + (ty, tx)
                    for _ in range(30):
                        c = a - r.integers(-s.reach, n + s.reach, 2)
                        if (c < 0).any() or (c > px.HW - n).any(): continue
                        l = lab[c[0]:c[0] + n, c[1]:c[1] + n]
                        if (l == 1).sum() >= MIN and (l == 0).sum() >= MIN: break
                    else: continue
                    y, x = int(c[0]), int(c[1]); V = np.array(s.v[w][:, y:y + n, x:x + n]); B = s.v[w][:, ty:ty + 160, tx:tx + 160]; E = np.zeros((px.NL, 160, 160), np.float32); E[:, mb0] = np.asarray(f) * (ink.iqr[ink.w[i]] / ink.iqr[ink.w[j]]); ua, ub = put2(s, B, i, e, ma, moved(E, dy, dx, 0), mb, w, ty, tx, (j, dy, dx)); y0, x0, y1, x1 = max(y, ty), max(x, tx), min(y + n, ty + 160), min(x + n, tx + 160); g = lambda v: (v.astype(np.float32) - s.st[w][0]) / s.st[w][1]      # ARMS: the one change (ua, ub)
                    def put(u): v = V.copy(); v[:, y0 - y:y1 - y, x0 - x:x1 - x] = u[:, y0 - ty:y1 - ty, x0 - tx:x1 - tx]; return g(v)
                    return put(ua), put(ub), l.copy(), np.where(l == 255, 255, 1 - np.minimum(l, 1)).astype(np.uint8), g(V), (s.w[w], int(h[0]))
            raise AssertionError('no pair found')
        def at(s, k):
            X, Y = np.empty((16, px.NL, n, n), np.float32), np.empty((16, n, n), np.uint8)
            for j in range(8):
                r = np.random.default_rng([seed, 8686, k, j]); va, vb, la, lb, _, _ = s.duo(r); g, o, tl = r.standard_normal(3) * .1; q = int(r.integers(4)); f = r.random() < .5
                for m, v, l in ((j, va, la), (8 + j, vb, lb)): v = v * np.float32(np.exp(g)) + np.float32(o) + np.float32(tl) * z; v, l = np.rot90(v, q, axes=(1, 2)), np.rot90(l, q); X[m], Y[m] = (v[..., ::-1], l[..., ::-1]) if f else (v, l)
            return X, Y
# --- end
    p.__class__ = Swap; p.ink_ = ink; return p
def pool(arm, a2, px, D, TU, W, c, s, src, ink):
    global MODE; MODE = 'X' if arm == 'MX' else arm; real = T3.pool('RP', a2, px, D, TU, W, c, s, src, None); return real if arm == 'MB' else X.Mix(real, swapped(L.pool0('S', a2, px, D, TU, W, c, s, src, ink), ink, px, M.ts(c, s)), M.ts(c, s))
def code(): return {'train3arms4.py': A.md5f(os.path.abspath(__file__))} | X.code()
if __name__ == '__main__':
    p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'ink', 'out', 'todo')]; p.add_argument('--steps', type=int, required=True); p.add_argument('--device', default='cpu', choices=['cpu', 'cuda']); p.add_argument('--helpers', type=int, default=0); p.add_argument('--dry', action='store_true'); a = p.parse_args(); cg5, px, a2, run = A.frozen(); stem3.add(px, a2); import torch; torch.set_num_threads(2); stem3.full_precision(); cv2.setNumThreads(1); sp = json.load(open(a.split)); arm, c, s = a.todo.split(':'); s = int(s)
    assert arm != 'MM' or (KREF and BETA is not None), 'REFUSED: MM needs KREF and BETA written in'; assert arm != 'MR' or (KREF_R and BETA_R is not None), 'REFUSED: MR needs KREF_R and BETA_R written in'
    assert arm in ('MS', 'MH', 'MF', 'MN', 'MM', 'MR') and s in X.SEEDS[c] and (a.dry or a.steps == X.STEPS and G.STRONG == 1 and not G.DRYSET), 'REFUSED: not the filed run'; os.makedirs(a.out, exist_ok=True); nm = f'T3__{arm}__{c}__s{s}'; f = f'{a.out}/{nm}'; assert not os.path.exists(f + '.json'), 'done already'
    D, TU, W, src, ink = T3.world(a, px, a2, c, s, sp, True); z = pool(arm, a2, px, D, TU, W, c, s, src, ink); z = C.Ahead(z, a.helpers, a.steps) if a.helpers else z; t = time.time(); m, loss = a2.train(z, X.NET, M.ts(c, s), a.steps, a.device); torch.save({k: v.cpu() for k, v in m.state_dict().items()}, f + '.pt')
    json.dump(dict(arm=arm, cell=c, seed=s, net=X.NET, steps=a.steps, dry=a.dry, pairs=X.PAIRS, train_loss=loss, sec=time.time() - t, code=code(), weights=A.md5f(f + '.pt'), split=A.md5f(a.split), device=a.device, gpu=torch.cuda.get_device_name(0) if a.device == 'cuda' else a.device, torch=torch.__version__, precision=stem3.precision() | dict(params=stem3.dtypes(m))), open(f + '.json.tmp', 'w')); os.replace(f + '.json.tmp', f + '.json'); print(f'RUN {nm}: {time.time() - t:.0f} s for {a.steps} steps', flush=True)

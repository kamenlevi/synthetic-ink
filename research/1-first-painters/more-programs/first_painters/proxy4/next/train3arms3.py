"""ARM MM, MM-BETA FORM (DRAFT; the test rulesb54420b section 2 and (145) 57974add; the lead 10:13): train3arms2.py 65507e89 with ONE more mode, MM. Every other mode is train3arms2's, byte for byte in what it renders.
 MM  MULTIPLICATIVE INK LAYER: MX's letters, places, strengths, swap partners and random streams, unchanged; only how a painted letter goes onto its host changes. Instead of adding MX's change E inside the letter's mask m, MM multiplies the host's layers s+1 .. s+4 there:
     x'[s+d] = x[s+d] + k R_Z[d] (G x[s+d] + BETA (x[s+d] - G x[s+d])),  G = Gaussian sigma 1.2 px over the layer, d = 1..4, inside m only ((145): the low-pass gets the full gain, the fine detail BETA of it); every other layer and every px outside m unchanged (so MM = MX = the host outside letters, byte for byte).
     R_Z = lab bench's [.1283, .1440, .0769, .0166] (plant3/out/RZ.npz 2314233e, TR2 (i)'s core medians; pinned again when lab bench's (iii) PF0 fixes it).
     s = the letter's surface layer on ITS host: round(mean over m of train3arms2.height(B)), the writing interface MS uses; layers past 16 are skipped (counted by the gates).
     k = the letter's strength relative to MX's: the mean over m of MX's summed change (sum over the 17 layers of E) divided by KREF, fitted ONCE by gate_mm.py --fit together with BETA (starting from MX's MEAN of that over the gate sample, scaled so gate 1's place-weighted core rise equals R_Z), written here before training. So MX's strength spectrum (faint-weighted) and its letters carry over, and the MEAN rise is real faint ink's.
     BETA: fixed ONCE, reader-free, by gate_mm.py --fit on MM's own gate sample so that gate 2's pooled h ratio is 1.079; written here and pinned by md5 before any training; never refitted.
     Rounded and clipped to 0..255 as MX.
"""
import argparse, json, os, sys, time; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import cv2, numpy as np, train3mix as X; L, T3, G, A, C = X.L, X.T3, X.G, X.A, X.C; M, stem3 = T3.M, T3.stem3; MAXD, SIG, SHAM, SHARE = 6., 2., 200, .40; ZZ = np.arange(17.)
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
MODE = 'X'; LOG = None; R_Z = (.12830908, .14404386, .0769363, .01663337); KREF = None; BETA = None      # KREF: MX's MEAN letter-mean summed change over gate_mm.py's sample; BETA: (145)'s fit; both written in before filing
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
        if LOG is not None: Ea = np.zeros(B.shape); Ea[:, ma] = e; h = height(B); LOG.append(dict(B=np.asarray(B), Ea=Ea, Eb=np.asarray(Eb, float), ma=ma, mb=mb, K=s.ink_.lab[i] == 1, h=h, hs=None, b=False, w=s.w[w]))
        return o
    Ea = np.zeros(B.shape, np.float64); Ea[:, ma] = e; Eb = Eb.astype(np.float64); h = hs = height(B)
    if MODE == 'MM':
        KREF and BETA is not None or (_ for _ in ()).throw(AssertionError('KREF / BETA not set'))
        Ea, Eb = mm(B, Ea, ma), mm(B, Eb, mb)
        if LOG is not None: LOG.append(dict(B=np.asarray(B), Ea=Ea, Eb=Eb, ma=ma, mb=mb, K=s.ink_.lab[i] == 1, h=h, hs=None, b=False, w=s.w[w], s=int(np.rint(h[ma].mean())) if ma.any() else -1, sb=int(np.rint(h[mb].mean())) if mb.any() else -1))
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
def code(): return {'train3arms3.py': A.md5f(os.path.abspath(__file__))} | X.code()
if __name__ == '__main__':
    p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'ink', 'out', 'todo')]; p.add_argument('--steps', type=int, required=True); p.add_argument('--device', default='cpu', choices=['cpu', 'cuda']); p.add_argument('--helpers', type=int, default=0); p.add_argument('--dry', action='store_true'); a = p.parse_args(); cg5, px, a2, run = A.frozen(); stem3.add(px, a2); import torch; torch.set_num_threads(2); stem3.full_precision(); cv2.setNumThreads(1); sp = json.load(open(a.split)); arm, c, s = a.todo.split(':'); s = int(s)
    assert arm != 'MM' or (KREF and BETA is not None), 'REFUSED: MM needs KREF and BETA written in'
    assert arm in ('MS', 'MH', 'MF', 'MN', 'MM') and s in X.SEEDS[c] and (a.dry or a.steps == X.STEPS and G.STRONG == 1 and not G.DRYSET), 'REFUSED: not the filed run'; os.makedirs(a.out, exist_ok=True); nm = f'T3__{arm}__{c}__s{s}'; f = f'{a.out}/{nm}'; assert not os.path.exists(f + '.json'), 'done already'
    D, TU, W, src, ink = T3.world(a, px, a2, c, s, sp, True); z = pool(arm, a2, px, D, TU, W, c, s, src, ink); z = C.Ahead(z, a.helpers, a.steps) if a.helpers else z; t = time.time(); m, loss = a2.train(z, X.NET, M.ts(c, s), a.steps, a.device); torch.save({k: v.cpu() for k, v in m.state_dict().items()}, f + '.pt')
    json.dump(dict(arm=arm, cell=c, seed=s, net=X.NET, steps=a.steps, dry=a.dry, pairs=X.PAIRS, train_loss=loss, sec=time.time() - t, code=code(), weights=A.md5f(f + '.pt'), split=A.md5f(a.split), device=a.device, gpu=torch.cuda.get_device_name(0) if a.device == 'cuda' else a.device, torch=torch.__version__, precision=stem3.precision() | dict(params=stem3.dtypes(m))), open(f + '.json.tmp', 'w')); os.replace(f + '.json.tmp', f + '.json'); print(f'RUN {nm}: {time.time() - t:.0f} s for {a.steps} steps', flush=True)

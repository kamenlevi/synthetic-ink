"""lab fine clear2.py: CLEAR ink against bare papyrus and against paint on the SAME outlines and spots (PLAN_FINE amendment 1). Replaces prep_clear.py, go_real.py and jfeat.py for clear letters.
prep SIDE | go SIDE WORKER NW | test
Skeptic fixes: distance comes from the WHOLE piece, the box only selects px (1); a flat arm with the letter's own mean change and a deep-core feature set (2); one shared mask for all arms of a letter (3); bare spots under the same 1 % hole rule (6); shifted labels never use the piece's own px (8).
Arms, all on one letter's outline: 0 letter | 1 near bare | 2 far 1 | 3 far 2 | on near bare: 4 flat (letter's own mean change per layer, crisp border) | 5 today's rule (DVA4's formula) | on the letter: 6 FINE + 5 % | 7 pattern plant (same strength, skewed)."""
import sys, os, json, csv, time; sys.path[:0] = ['LABS/fine/code', 'LABS/learned/code']
from prep_f import *; from prep_clear import LISTS, ROOT; import hashlib; from meas import measure, bands, G
BOX, PAD, FAR = 32, 40, 11; ARMS = ['letter', 'near', 'far1', 'far2', 'flat', 'today', 'plant5', 'plantskew']
XS, YS = (-7, -5, -3, -1, 1, 3, 5, 7, 11), (1, .833, .769, .667, .583, .500, .389, .269, 0); OFFS, AMP, TEX, KMED = (-1, 0, 1, 2), (.0647, .1040, .1243, .1040), .76, .75
cen = lambda h: np.pad(np.ones((2 * h, 2 * h), bool), C - h)
def pick(free, vz, need, cy, cx, g):
    """three spots, need = px that must be bare; the same 1 % hole rule as for the letter"""
    H, W = free.shape; F = cv2.erode(free.astype(np.uint8), need.astype(np.uint8), anchor=(C, C), borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool); F[:C] = 0; F[H - C + 1:] = 0; F[:, :C] = 0; F[:, W - C + 1:] = 0; q = np.argwhere(F); u = []
    if not len(q): return u
    good = lambda p: vz[p[0] - C:p[0] + C, p[1] - C:p[1] + C][need].mean() < .01; d = np.maximum(abs(q[:, 0] - cy), abs(q[:, 1] - cx)) + g.random(len(q))
    for r in range(3):
        o = np.argsort(d)[:4000:20] if r == 0 else g.permutation(len(q))[:400]
        for j in o:
            p = q[j]
            if all(max(abs(p[0] - a), abs(p[1] - b)) >= 32 for a, b in u) and good(p): u.append((int(p[0]), int(p[1]))); break
        else: return u
    return u
def one(v, t, Pp, lab, vz, free, r, g):
    """one patch of one piece -> dict or the reason it is dropped"""
    c = lab[int(r['y']), int(r['x'])]; k = lab == c; c > 0 and int(k.sum()) == int(r['area']) or stop('clear piece not found again'); H, W = t.shape; q = np.argwhere(k[C:H - C + 1, C:W - C + 1]) + C
    if not len(q): return 'border'
    for cy, cx in q[g.permutation(len(q))[:6]]:
        s = (slice(cy - C, cy + C), slice(cx - C, cx + C)); y0, x0 = max(cy - C - 32, 0), max(cx - C - 32, 0); w = k[y0:cy + C + 32, x0:cx + C + 32]; sd = sdist(w)[cy - C - y0:cy + C - y0, cx - C - x0:cx + C - x0]; ins = sd <= 0; box = cen(BOX)
        if (ins & box).sum() < 200 or ((sd > 2) & box).sum() < 200: why = 'thin or full'; continue          # needs both ink and surroundings in the box
        if vz[s][ins & box].mean() >= .01: why = 'holes'; continue
        need = (sd <= FAR) & cen(PAD); u = pick(free, vz, need, cy, cx, g)
        if len(u) < 3: why = 'no bare'; continue
        z = [s] + [(slice(a - C, a + C), slice(b - C, b + C)) for a, b in u]; bad = np.zeros(sd.shape, bool)
        for j, e in enumerate(z): bad |= ((t[e] >= 64) | ~Pp[e] | (vz[e] >= .5)) & (~ins if j == 0 else True) & ~(ins & (j == 0))
        return dict(X=np.stack([v[(slice(None),) + e] for e in z]), sd=sd.astype(np.float32), bad=bad & ~ins, t=t[s], yx=[(int(cy), int(cx))] + u)
    return why
def today(B, ins, sd, s, k=KMED):
    """lab learned's rebuild of DVA4's rule (proof.py), at its median strength"""
    w = np.interp(sd, XS, YS); sup = w > 0; O = np.zeros(B.shape, np.float32)
    for o, A in zip(OFFS, AMP):
        z = s + o
        if 0 <= z < 17: m = (B[z][sup] * w[sup]).sum() / w[sup].sum(); O[z][sup] = k * A * B[z][ins].mean() * w[sup] * ((1 - TEX) + TEX * B[z][sup] / max(m, 1))
    return O
def arms(X, sd, s):
    a, b = X[0].astype(np.float32), X[1].astype(np.float32); ins = sd <= 0; sel = ins & cen(BOX); u8 = lambda z: np.clip(np.round(z), 0, 255).astype(np.uint8); fl = (a[:, sel].mean(1) - b[:, sel].mean(1))[:, None, None] * ins[None]
    f = a - np.moveaxis(G(np.moveaxis(a, 0, -1).copy(), 2.), -1, 0); w = np.clip((3 - sd) / 3, 0, 1)[None]; r = np.sqrt((f[:, sel] ** 2).mean(1))[:, None, None]; h = f + .15 * (f * f / r - r); h *= r / np.sqrt((h[:, sel] ** 2).mean(1))[:, None, None]
    band = lambda y: (lambda z: np.sqrt((((z - G(z, 2.))[sel]) ** 2).mean(0)))(np.moveaxis(y, 0, -1).astype(np.float32)); r0 = band(a); gn = .05 * .1 / np.maximum(band(a + .1 * w * f) / r0 - 1, .02)          # gain per layer that makes the BAND 5 % stronger (x - blur of a scaled band is a little less than the band)
    return np.concatenate([X, np.stack([u8(b + fl), u8(b + today(b, ins, sd, s)), u8(a + gn[:, None, None] * w * f), u8(a + w * (h - f))])])
g0 = np.random.default_rng(892000); FL = []
for _ in range(160): k = g0.standard_normal((3, 5, 5)) * (g0.random((3, 1, 1)) < .7); k = k if k.any() else g0.standard_normal((3, 5, 5)); k -= k.mean(); FL.append((int(g0.integers(3, 13)), (k / np.linalg.norm(k)).astype(np.float32)))
def feats(V, sd, bad):
    """-> ALL (arms, ...) and DEEP (arms, ...). FINE band / the far spots' FINE rms (one divisor for every arm). ALL: whole stroke + means by distance. DEEP: px 6 or more inside, no distance means"""
    box = cen(BOX); nr = None; F = [np.moveaxis(v, 0, -1).astype(np.float32) for v in V]; F = [x - G(x, 2.) for x in F]; m = {'ALL': (sd <= 0) & box, 'DEEP': (sd <= -6) & box}; nr = np.sqrt((F[2][m['ALL']] ** 2 + F[3][m['ALL']] ** 2).mean(0) / 2 + 1e-3); O = {k: [] for k in m}
    for f in F:
        f = f / nr; g = [f] + [G(f, s) for s in (.7, 1., 1.4)]; bs = [g[0] - g[1], g[1] - g[2], g[2] - g[3], g[3]]; a, b = (cv2.filter2D(f, -1, np.array(k, np.float32)) for k in ([[-.5, 0, .5]], [[-.5], [0], [.5]])); R = [sum(cv2.filter2D(f[..., l + j], -1, k[j]) for j in range(3)) for l, k in FL]
        for n, M in m.items():
            if M.sum() < 150: O[n].append(None); continue
            o = [.5 * np.log((q[M] ** 2).mean(0) + 1e-6) for q in bs]; c = f[M]; q = c - c.mean(0); s = q.std(0) + 1e-6; z = q / s; r = z.T @ z / len(z); o += [np.clip((z ** 3).mean(0), -3, 3), np.log((z ** 4).mean(0))] + [np.array([r[l, l - L] for l in range(L, 17)]) for L in (1, 2, 4)]
            A, B, X2 = (a[M] ** 2).mean(0), (b[M] ** 2).mean(0), (a[M] * b[M]).mean(0); o += [(A - B) / (A + B), 2 * X2 / (A + B), np.log(A + B) - 2 * np.log(s)]
            if n == 'ALL':
                for lo, hi in ((-99, -4), (-4, -2), (-2, 0), (0, 2), (2, 5)): w = (sd > lo) & (sd <= hi) & box & ~bad; o.append(f[w].mean(0) if w.sum() > 15 else np.zeros(17))
            tt = []
            for y in R: y = y[M]; tt += [.5 * np.log((y ** 2).mean() + 1e-6), float((y > .5).mean() - (y < -.5).mean())]
            O[n].append(np.concatenate(o + [np.array(tt)]).astype(np.float32))
    return O
def shift(x, sd, bad, D=(0, 4, 8, 12, 16)):
    """label shifted by d px; the shifted px that still lie on the piece (sd <= 2) are left out"""
    f, m, _ = bands(np.moveaxis(x, 0, -1).astype(np.float32)); c = (sd <= -2) & cen(BOX); O = np.full((len(D), 3, 17), np.nan, np.float32); X = np.moveaxis(x, 0, -1).astype(np.float32)
    for j, d in enumerate(D):
        A = []
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)) if d else ((0, 0),):
            y, z = np.nonzero(c); y, z = y + dy * d, z + dx * d; k = (y >= 0) & (y < 128) & (z >= 0) & (z < 128); y, z = y[k], z[k]; k = ~bad[y, z] & ((sd[y, z] > 2) if d else True); y, z = y[k], z[k]
            if len(y) >= 60: A.append([(f[y, z] ** 2).mean(0), (m[y, z] ** 2).mean(0), X[y, z].mean(0)])
        if A: O[j] = np.mean(A, 0)
    return O
def surf(side):
    """DVA4's own surface layer per window, read off its paint (it paints s-1 .. s+2, so s = first painted layer + 1); median per side for windows it never painted"""
    z = np.load(f'LABS/loop_r4/out/T0PRE_r4parent_{side}.npz'); H = np.load(f'{OUT}/HOST_{side}.npz')['H']; o = {}
    for i, w in enumerate(z['win'].astype(str)):
        d = (z['X'][i] != H[i]).any((1, 2))
        if d.sum() >= 2: o.setdefault(w, []).append(int(np.flatnonzero(d)[0]) + 1)
    s = {w: int(np.median(q)) for w, q in o.items()}; return s, int(np.median(list(s.values())))
def prep(side):
    os.path.exists(f'{ROOT}/EXT_YES_CLEAR.txt') or stop('no the judge yes on file'); f = f'{ROOT}/CLEAR_LIST_{side}.tsv'; hashlib.md5(open(f, 'rb').read()).hexdigest() == LISTS[side] or stop('list md5'); R = list(csv.DictReader(open(f), delimiter='\t')); {r['window'] for r in R} <= {r['window'] for r in donors(side)} or stop('window not on the donor list')
    kit = f'{KITS}/{SIDE[side][0]}'; st = json.load(open(f'{kit}/STORES.json'))['stores']; sv, T, PB = (rows(f'{kit}/{n}_0.npy') for n in ('sv', 't', 'pap')); raw = open(f'{OUT}/F_clear{side}.bin', 'wb'); A = []; D = {}; t0 = time.time()
    for wi, w in enumerate(sorted({r['window'] for r in R})):
        i = st[w][1]; v = sv(i); t = T(i); Pp = np.unpackbits(PB(i), axis=-1).astype(bool)[:, :t.shape[1]]; lab, _ = ndi.label((t >= 128) & Pp); vz = (v == 0).mean(0); free = ~(t >= 64) & Pp & (vz < .5)
        for r in (r for r in R if r['window'] == w):
            o = one(v, t, Pp, lab, vz, free, r, np.random.default_rng([891000, ord(side), wi, int(r['area'])]))
            if isinstance(o, str): D[o] = D.get(o, 0) + 1
            else: raw.write(o.pop('X').tobytes()); A.append((o, r))
    raw.close(); pack(f'{OUT}/F_clear{side}', (len(A), 4, 17, 2 * C, 2 * C)); np.savez_compressed(f'{OUT}/FM_clear{side}.npz', **{k: np.stack([a[0][k] for a in A]) for k in ('sd', 'bad', 't')}, yx=np.array([a[0]['yx'] for a in A]), win=np.array([a[1]['window'] for a in A]), place=np.array([a[1]['place'] for a in A]), area=np.array([int(a[1]['area']) for a in A]), tmed=np.array([float(a[1]['t_median']) for a in A]), lg=np.array([a[1]['line_or_gap'] for a in A]))
    print('side', side, 'listed', len(R), 'patches', len(A), 'places', len({a[1]['place'] for a in A}), 'dropped', D, 'peak GB', round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2), f'{time.time() - t0:.0f} s')
def go(side, w, nw):
    M = np.load(f'{OUT}/FM_clear{side}.npz'); sd, bad = M['sd'], M['bad']; fn = f'{OUT}/F_clear{side}.npy'; A = np.load(fn, mmap_mode='r'); off, sh = A.offset, A.shape[1:]; del A; sz = int(np.prod(sh)); S, sdef = surf(side); I = np.arange(len(sd))[w::nw]; R, FA, FD, SH, dp = {}, [], [], [], []; box = cen(BOX)
    for i in I:
        X = np.fromfile(fn, np.uint8, sz, offset=off + i * sz).reshape(sh); V = arms(X, sd[i], S.get(str(M['win'][i]), sdef)); q = np.where(box, sd[i], 999.)          # px outside the box belong to no region
        for k, z in measure(V, (q <= 0), q, bad[i]).items(): R.setdefault(k, []).append(z)
        o = feats(V, sd[i], bad[i]); FA.append(np.stack(o['ALL'])); dp.append(o['DEEP'][0] is not None); FD.append(np.stack(o['DEEP']) if dp[-1] else None); SH.append(shift(X[0], sd[i], bad[i]))
    n = next((d.shape for d in FD if d is not None), (8, 1)); FD = np.stack([d if d is not None else np.full(n, np.nan, np.float32) for d in FD])
    np.savez(f'{B_OUT}/C_{side}_{w}.npz', idx=I, place=M['place'][I], ALL=np.stack(FA), DEEP=FD, deep=np.array(dp), shift=np.stack(SH), tcore=np.array([M['t'][i][(sd[i] <= -2) & box].mean() if ((sd[i] <= -2) & box).any() else np.nan for i in I]), **{k: np.stack(v) for k, v in R.items()}); print(side, w, len(I), 'deep', int(np.sum(dp)), 'peak GB', round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2))
B_OUT = f'{ROOT}/out'
def test():
    g = np.random.default_rng(0); t = np.zeros((1024, 1024), np.uint8); t[300:700, 400:430] = 230; t[300:330, 400:600] = 230; P = np.ones(t.shape, bool); v = np.stack([cv2.GaussianBlur(g.normal(0, 1, t.shape).astype(np.float32), (0, 0), 1.5) for _ in range(17)]); v = (90 + v / v.std() * 14 + 6 * (t >= 128)).clip(1, 255).astype(np.uint8); v[:, 100:300, 700:900] = 0
    lab, _ = ndi.label(t >= 128); q = np.argwhere(lab == 1); y, x = q[len(q) // 2]; vz = (v == 0).mean(0); free = (t < 64) & (vz < .5); o = one(v, t, P, lab, vz, free, dict(y=y, x=x, area=int((lab == 1).sum())), g); r = [('patch made', isinstance(o, dict))]; X, sd, bad = o['X'], o['sd'], o['bad']; cy, cx = o['yx'][0]; k = (lab == 1)[cy - C:cy + C, cx - C:cx + C]
    r += [('distance is the whole piece\'s, no false edge at the box', (sd <= 0).sum() == k.sum() and np.array_equal(sd <= 0, k)), ('bare spots: no label and no holes where measured', all((t[a - C:a + C, b - C:b + C][(sd <= 11) & cen(PAD)] < 64).all() and vz[a - C:a + C, b - C:b + C][(sd <= 11) & cen(PAD)].mean() < .01 for a, b in o['yx'][1:]))]
    V = arms(X, sd, 7); m = (sd <= 0) & cen(BOX); fr = lambda z: np.sqrt(((lambda a: (a - G(a, 2.))[m] ** 2)(np.moveaxis(z, 0, -1).astype(np.float32))).mean()); r += [('8 arms', V.shape[0] == 8), ('flat has the letter\'s mean per layer', abs(V[4][:, m].mean(1) - X[0][:, m].mean(1)).max() < .6), ('plant 5 % is 5 %', abs(fr(V[6]) / fr(V[0]) - 1.05) < .01), ('pattern plant keeps the strength', abs(fr(V[7]) / fr(V[0]) - 1) < .02), ('today paints 4 layers', (V[5] != V[1]).any((1, 2)).sum() == 4), ('nothing changes 11 px outside', not (V[4:6] != V[1])[:, :, sd > 11].any())]
    f = feats(V, sd, bad); d = f['ALL']; r += [('features finite, letter differs from near', np.isfinite(np.stack(d)).all() and not np.allclose(d[0], d[1])), ('deep set given or refused as a whole', len({a is None for a in f['DEEP']}) == 1)]; s = shift(X[0], sd, bad); r.append(('shifted label is dimmer than the label', s[0, 2].mean() > np.nanmean(s[2, 2]) + 3)); q = np.where(cen(BOX), sd, 999.); z = measure(V, q <= 0, q, bad); r.append(('statistics made for 8 arms', z['fine'].shape[0] == 8 and np.isfinite(z['fine'][:, 0]).all()))
    [print('PASS' if b else 'FAIL', a) for a, b in r]; sys.exit(0 if all(b for _, b in r) else 1)
if __name__ == '__main__': dict(prep=lambda: prep(sys.argv[2]), go=lambda: go(sys.argv[2], int(sys.argv[3]), int(sys.argv[4])), test=test)[sys.argv[1]]()

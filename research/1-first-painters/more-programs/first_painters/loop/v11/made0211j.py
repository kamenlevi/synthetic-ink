"""the painter lab made0211j.py: new letters out of REAL 0139 ink on given bare papyrus, each with its bare twin, in Atra v11's form.
Maker: lab endless's join139.py / join2.py, unchanged and md5-pinned (cap 24, seams blended over 1 px). THE LOOK is lab learned4's v11ink.put() (0ed664f8; hostx squeeze 3f094895): the smooth part squeezed 1.55 +- .15 in depth, the texture as strong as the host's ring times 1 to 1.5, all blocks moved by ONE whole number of layers where the ground's sheet lies deeper than 0139's, every layer at the ring's level; every piece, ink or bare, is first measured against the bare papyrus right beside it in its own window (the same function for both); all other numbers come from the BARE pieces and go on both, so no step tells them apart. Mine: which outline lies where, their size, a depth taper for half of them, labels, twins, the count of used ink.
GROUND = a folder in v11's form (x.npy (n, 17, 256, 256) raw grey, y.npy (n, 256, 256) 0 bare / 255 unknown, src.npy); only its papyrus is painted on.
Out: x, y, pair, src, INFO.json. Crop 2k is a letter crop, 2k + 1 its twin: equal everywhere except inside the outlines and their 6 px rim. Labels: inside 1 (letter) or 0 (twin), rim 255, elsewhere the ground's own.
"""
import sys, os, json, hashlib, time
sys.path[:0] = ['LABS/endless/code']
import numpy as np, cv2
md5 = lambda f: hashlib.file_digest(open(f, 'rb'), 'md5').hexdigest(); stop = lambda t: sys.exit(f'REFUSED: {t}'); E = 'LABS/endless'
PIN = {f'{E}/code/join.py': 'c8aeb9adc27f21dfc46b651362b45a6f', f'{E}/code/join2.py': 'd4a3f1631fd527d0bced9622b75bf3ed', f'{E}/code/join139.py': 'fc5574bc7c78175f625ae2248015bd26', 'LABS/ink0211/code/hostx.py': '3f094895af0b6b95aa89314be220fb51'}
for f, m in PIN.items(): md5(f) == m or stop(f'{f} changed')
sys.path.insert(1, 'LABS/ink0211/code'); import join139 as J9, join2 as J2, hostx as HX
# four lines after lab learned4's v11ink.py (0ed664f8)
G24 = lambda a: cv2.GaussianBlur(a, (0, 0), 24., borderType=cv2.BORDER_REFLECT_101)
def smooth(V): X = V.astype(np.float32); ok = (X > 0).astype(np.float32); return np.stack([G24(X[l] * ok[l]) / np.maximum(G24(ok[l]), .02) for l in range(17)])
def top(p): s = p.copy(); s[1:-1] = .25 * p[:-2] + .5 * p[1:-1] + .25 * p[2:]; return int(s[2:12].argmax()) + 2
def down(z, k): p = np.arange(17) - k; return z[np.where(p < 0, -p, np.where(p > 16, 32 - p, p))]          # every block the same whole number of layers deeper
MARKS = 'LABS/first_painters/loop/v11/MARKS_0139.npz'; md5(MARKS) == '911d434da6ada36f0da0340dbc62d63e' or stop('MARKS_0139.npz changed'); top_soft = lambda z: np.where(z > 230, 230 + 24 * (1 - np.exp(-np.maximum(z - 230, 0) / 24)), z)          # no burnt px (lab inkspec 14:12:24)
DROP = 'LABS/endless/out/DROP_0139.npy'; md5(DROP) == '5c1d6983ceb2776f7ba3978309291c40' or stop('DROP_0139.npy changed')
SCAN = 'LABS/first_painters/loop/v11/SCAN_0139.npz'; md5(SCAN) == 'f009cd06c0d3b66ad2149451f9d4249f' or stop('SCAN_0139.npz changed')
S, N, RIM, G, W = 256, 128, 6, 240, 1024


class Maker(J2.Maker):
    """join2's maker on join139's bank: the same two lines as Maker139, which stands on join.py"""
    def __init__(s):
        super().__init__(J9.BANK); z = np.load(J9.BANK); f = {a: np.load(a, mmap_mode='r') for a in set(z['store'].astype(str))}; s.V = [f[a][b] for a, b in zip(z['store'].astype(str), z['srow'])]; K = np.load(MARKS); size = K['size']; (K['win'].astype(str) == s.win).all() or stop('another bank than MARKS_0139'); dr = np.load(DROP, allow_pickle=False).ravel(); assert set(np.flatnonzero(size > 60000).tolist()) <= set(dr.tolist()); k = np.setdiff1d(np.arange(s.n), dr); s.cut = k          # lab moveteach 14:14:50: 213 cuts of 114 marks; the 5 marks over 60,000 px are run-together patches, their 15 cuts (lab endless's final DROP_0139) give neither ink nor outlines
        Q = np.load(SCAN); s.low = np.array([np.where(np.repeat(np.repeat(Q[w], 4, 0), 4, 1) > 0, l, 0) for w, l in zip(s.wins, s.low)]).astype(s.low.dtype)          # lab real3 15:51:11: 0139's labels end where their scan ends; papyrus outside (two cells of 16 px more) is 'nobody looked', not bare, so it gives no twin and no level
        s.idx, s.win, s.place, s.yx, s.w, s.sd, s.sd4, s.mark = s.idx[k], s.win[k], s.place[k], s.yx[k], s.w[k], s.sd[k], s.sd4[k], K['mark'][k]; s.n = len(k)


    def blocks(s, P, q, g, fine=1.):
        """the joined ink block and its bare twin before they are laid down: make()'s own lines. q None: the pieces keep their raw grey (lab endless 13:46:05: middle and spread follow a window's share of air, not its papyrus; one scroll = one scale), and look() sets strength and level"""
        A = [p[4] for p in P]; I, B, ri, rb = [], [], [], []
        for p in P:
            w = s.w[p[0]]; y, x = s.corner(p, N); a = s.px(w, y, x, p[3], N); v, yb, xb, b = s.bare_px(w, p[4], p[3], g, N, ())
            if q is None: a, b = a.astype(np.float32), b.astype(np.float32); ri.append(s.beside(w, y, x, p[3], p[4], a)); rb.append(s.beside(v, yb, xb, p[3], p[4], b))
            else: a, b = s.scale(a, w, q), s.scale(b, v, q)
            I.append(a); B.append(b)
        ref = None
        if q is None:
            if any(r is None for r in ri + rb): return None
            ref = np.mean(rb, 0); I, B = ([np.where(z > 0, np.maximum(z - r + ref, 1e-3), 0).astype(np.float32) for z, r in zip(Z, R)] for Z, R in ((I, ri), (B, rb)))
        return (*s.join(I, A, 'bands', fine), *s.join(B, A, 'bands', fine), ref)

    def beside(s, w, y, x, f, A, z):
        """by layer: the mean grey of the bare papyrus nearest to the piece, in its own window"""
        m = np.zeros((N, N), bool); a, b, c, d = max(y, 0), min(y + N, W), max(x, 0), min(x + N, W); m[a - y:b - y, c - x:d - x] = np.repeat(np.repeat(s.low[w] == 255, 4, 0), 4, 1)[a:b, c:d]; m = m[::-1 if f & 1 else 1, ::-1 if f & 2 else 1] & (z > 0).all(-1); u = np.where(m, G24(A.astype(np.float32)), 0)
        return None if m.sum() < 400 or u.sum() < 20 else (z * u[..., None]).sum((0, 1)) / u.sum()


def look(Ci, Cb, on, sd, hz, g, ref, dl=0):
    """ink block, bare block (N, N, 17) -> both with 0211's look for the spot hz (17, N, N); None if the ring round the spot is too small or its sheet lies elsewhere"""
    ring = (sd > RIM) & (sd <= 16) & (hz > 0).all(0)
    if ring.sum() < 300 or not 4 + dl <= top(hz[:, ring].mean(1)) <= 9 + dl: return None
    Z = [np.where(on, np.moveaxis(c, -1, 0), 0).astype(np.float32) for c in (Ci, Cb)]; m = [smooth(z) for z in Z]; t = [np.where(on, z - a, 0) for z, a in zip(Z, m)]; k = slice(3, 13); st = lambda a, o: float(np.sqrt((a[k][:, o] ** 2).mean())); tp = top(ref)
    if not 4 <= tp <= 9: return None
    c = tp + .5; dz = 1.55 + float(g.uniform(-.15, .15)); rho = float(np.exp(g.uniform(0, np.log(1.5)))); tex = float(np.clip(rho * st(hz - smooth(hz), ring) / max(st(t[1], on), 1e-3), .1, 1.5)); z = [down(HX.squeeze(a, c, dz)[0] + tex * b, dl) for a, b in zip(m, t)]; rr = down(HX.squeeze(np.repeat(np.repeat(ref[:, None, None], N, 1), N, 2).astype(np.float32), c, dz)[0], dl)[:, 0, 0]; add = (hz[:, ring].astype(np.float32).mean(1) - rr)[:, None, None]; return z[0] + add, z[1] + add, dict(dz=round(dz, 3), tex=round(tex, 3), rho=round(rho, 3))


def small(sd, f):
    """the outline f times as large, round the middle; papyrus is never resampled. lab endless 13:41:02: the box's outer 8 px stay clear and the cut is rounded, else a stroke at the box's edge leaves a hard straight seam in a 256 px crop"""
    A = np.float32([[f, 0, (1 - f) * N / 2], [0, f, (1 - f) * N / 2]]); m = (cv2.warpAffine(sd.astype(np.float32), A, (N, N), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=99.) <= 0).astype(np.float32); m[:8] = m[-8:] = 0; m[:, :8] = m[:, -8:] = 0; return J2.signed(cv2.GaussianBlur(m, (0, 0), 4., borderType=cv2.BORDER_CONSTANT) > .5)


def spot(x, y, sd, g, taken):
    """a corner where the outline lies on papyrus without a hole, clear of the first letter; of 40 draws the one with the least 'unknown' papyrus under it"""
    R = sd < RIM + 1; full = (x > 0).all(0); best = None
    for _ in range(40):
        a, b = (int(v) for v in g.integers(0, S - N + 1, 2)); q = (slice(a, a + N), slice(b, b + N))
        if not full[q][R].all() or taken[q][R].any(): continue
        u = (y[q][R] == 255).mean()
        if best is None or u < best[0]: best = u, a, b
    return None if best is None else best[1:]


def sheets(M, X, Y):
    """the usual layer of the sheet: in the bank's bare papyrus, in the ground"""
    a, b = [], []
    for w in range(len(M.wins)): m = cv2.resize(M.low[w], (1024, 1024), interpolation=cv2.INTER_NEAREST)[::8, ::8] == 255; v = np.asarray(M.V[w][:, ::8, ::8]); a.append(top(v[:, m].astype(np.float32).mean(1)))
    q = [h for h in range(len(X)) if (Y[h] == 0).mean() > .5]          # as lab learned4's food_v11.py: crops at least half bare, and only their bare px
    for h in q[::max(1, len(q) // 200)]: v = np.asarray(X[h]); b.append(top(v[:, np.asarray(Y[h]) == 0].astype(np.float32).mean(1)))
    return float(np.median(a)), float(np.median(b)), np.bincount(b, minlength=12).tolist()


def make(gd, out, n, seed):
    X, Y, src = np.load(f'{gd}/x.npy', mmap_mode='r'), np.load(f'{gd}/y.npy', mmap_mode='r'), np.load(f'{gd}/src.npy', allow_pickle=False)
    set(np.unique(Y[:]).tolist()) <= {0, 255} or stop('the ground has px called ink'); os.path.exists(out) and stop(f'{out} exists')
    M = Maker(); os.makedirs(out); t0 = time.process_time(); g = np.random.default_rng([211139, seed]); order = np.concatenate([g.permutation(len(X)) for _ in range(3 * (n // len(X) + 1))]); use = np.zeros((len(M.wins), W + 2 * G, W + 2 * G), np.uint16); don = np.zeros(M.n, int); COR = M.yx + G - G // 2; rows, k, skipped = [], 0, 0; sh = sheets(M, X, Y); dl = int(round(sh[1] - sh[0])); abs(dl) <= 4 or stop(f'sheets {dl} layers apart'); print('sheet: bank', sh[0], 'ground', sh[1:], 'so all ink goes down by', dl, flush=True)
    x_ = np.lib.format.open_memmap(f'{out}/x.npy', 'w+', np.uint8, (2 * n, 17, S, S)); y_ = np.lib.format.open_memmap(f'{out}/y.npy', 'w+', np.uint8, (2 * n, S, S))
    for t, h in enumerate(order):
        if k == n: break
        H, L = np.array(X[h]), np.array(Y[h])
        if (H > 0).all(0).mean() < .5: skipped += 1; continue
        a, b = H.copy(), H.copy(); la, lb = L.copy(), L.copy(); taken = np.zeros((S, S), bool); got = []
        want = 1 + int(g.random() < .5)
        for j in range(8):
            if len(got) == want: break
            f = float(g.uniform(.7, 1.05)); sd = small(M.shape(g)[0], f)
            if (sd <= 0).sum() < 500: continue
            e = np.concatenate([sd[0], sd[-1], sd[:, 0], sd[:, -1]]); assert e.min() >= RIM, 'the outline reaches the edge of its box'
            at = spot(H, L, sd, g, taken)
            if at is None: continue
            r_ = g.permutation(M.n); only = r_[np.unique(M.mark[r_], return_index=True)[1]]; P, U = M.cover(sd, g, 24, (), cap=24, only=only)          # one cut a mark, drawn anew for every letter: marks with three cuts don't come three times as often
            if U.sum() > .03 * (sd < RIM).sum(): continue
            z = (slice(at[0], at[0] + N), slice(at[1], at[1] + N)); hz = H[(slice(None),) + z]; bl = M.blocks(P, None, np.random.default_rng([211, seed, t, j]))
            if bl is None: continue
            Ci, Li, Cb, Lb, ref = bl; on = (Li >= 0) & (Lb >= 0) & (sd < RIM)
            if on.sum() < .97 * (sd < RIM).sum(): continue
            z2 = look(Ci, Cb, on, sd, hz, g, ref, dl)
            if z2 is None: continue
            h0 = hz.astype(np.float32); wt = np.interp(sd, (0, RIM), (1, 0)).astype(np.float32) * on; o = dict(label=np.where(on, Li, -1))
            taper = bool(g.random() < .5)          # 0211's next sheet begins 8 layers on: half of the letters leave the host's outer layers alone
            w = wt[None] * (np.interp(np.arange(17), (0, 2, 12 + dl, 15 + dl), (0, 1, 1, 0))[:, None, None] if taper else 1); i, c = (np.where(h0 == 0, 0, np.clip(np.rint(h0 + w * (top_soft(v) - h0)), 1, 255)).astype(np.uint8) for v in z2[:2])
            R = sd < RIM; IN = (sd <= 0) & on
            for v, w in ((a, i), (b, c)): v[(slice(None),) + z] = np.where(R, w, v[(slice(None),) + z])
            for v, w in ((la, 1), (lb, 0)): v[z] = np.where(IN, w, np.where(R, 255, v[z]))
            taken[z] |= sd < RIM + 8; got.append([int(v) for v in at] + [round(f, 3), taper, int(IN.sum()), z2[2], sorted({int(M.cut[p[0]]) for p in P})])
            for p, (d, yy, xx, fl, _) in enumerate(P):          # the ledger: which px of which donor letter
                ys, xs = np.nonzero((o['label'] == p) & (sd <= 0)); u, v = ys + yy, xs + xx; u, v = (G - 1 - u if fl & 1 else u), (G - 1 - v if fl & 2 else v); ok = (u >= 0) & (u < G) & (v >= 0) & (v < G); use[M.w[d], u[ok] + COR[d][0], v[ok] + COR[d][1]] += 1; don[d] += int(ok.sum())
        if not got: skipped += 1; continue
        x_[2 * k], x_[2 * k + 1], y_[2 * k], y_[2 * k + 1] = a, b, la, lb; rows.append((int(h), got)); k += 1
    k == n or stop(f'only {k} pairs found room')
    x_.flush(); y_.flush(); pair = np.full(2 * n, -1, np.int32); pair[::2] = np.arange(n) * 2 + 1; np.save(f'{out}/pair.npy', pair); np.save(f'{out}/src.npy', src[np.repeat([r[0] for r in rows], 2)])
    u = use[use > 0].astype(float); there = np.zeros(use.shape, bool)
    for d in range(M.n): a, b = COR[d]; there[M.w[d], a:a + G, b:b + G] |= M.sd[d] <= 0          # cuts of neighbouring letters overlap: every px of the scan counts once
    nl = sum(len(r[1]) for r in rows); one = don.sum() / nl
    info = dict(name=os.path.basename(out), what="letters joined from real 0139 ink on the ground's papyrus, each with its bare twin", pairs=n, letters=sum(len(r[1]) for r in rows), seed=seed, core_s=round(time.process_time() - t0), skipped=skipped, sheet_bank=sh[0], sheet_ground=sh[1], sheet_ground_counts=sh[2], down=dl, ink_px_used=int((use > 0).sum()), ink_px_there=int(there.sum()), ink_px_a_letter=round(float(one)), uses_mean=round(float(u.mean()), 2), uses_most=int(u.max()), equal_letters=round(float(u.sum() ** 2 / (u ** 2).sum() / one), 1), donor_cuts=int((don > 0).sum()), donor_marks=len(set(M.mark[don > 0].tolist())), donor_places=len(set(M.place[don > 0].tolist())), donors=sorted({str(M.win[d]) for d in range(M.n) if don[d]}), grounds=gd, ground_x_md5=md5(f'{gd}/x.npy'), bank_md5=md5(J9.BANK), code_md5=md5(os.path.abspath(__file__)), pins=PIN, versions=dict(python=sys.version.split()[0], numpy=np.__version__, cv2=cv2.__version__), argv=sys.argv, x_md5=md5(f'{out}/x.npy'), y_md5=md5(f'{out}/y.npy'), rows=rows)
    json.dump(info, open(f'{out}/INFO.json', 'w')); print(json.dumps({a: b for a, b in info.items() if a not in ('rows', 'donors', 'pins')}, indent=1))


def check(gd, out):
    """from the files alone"""
    X, Y = np.load(f'{gd}/x.npy', mmap_mode='r'), np.load(f'{gd}/y.npy', mmap_mode='r'); x, y, pair = (np.load(f'{out}/{f}.npy', mmap_mode='r') for f in ('x', 'y', 'pair')); I = json.load(open(f'{out}/INFO.json')); bad = dict(outside=0, twin_outside=0, holes=0, labels=0, inkless=0, twin_ink=0, same=0); d = []
    for k, (h, got) in enumerate(I['rows']):
        H, a, b, la, lb = X[h], x[2 * k], x[2 * k + 1], y[2 * k], y[2 * k + 1]; m = la == 1; near = cv2.dilate(m.astype(np.uint8), np.ones((17, 17), np.uint8)) > 0
        bad['outside'] += int(((a != H).any(0) & ~near).sum()); bad['twin_outside'] += int(((b != H).any(0) & ~near).sum()); bad['holes'] += int((((a == 0) != (H == 0)) | ((b == 0) != (H == 0))).sum()); bad['labels'] += int((m & (lb != 0)).sum() + (~m & (la != lb)).sum()); bad['inkless'] += int(not m.any()); bad['twin_ink'] += int((lb == 1).any()); bad['same'] += int((a == b).all()); d.append(a[:, m].mean(1) - b[:, m].mean(1))
    p = bool((pair[::2] == np.arange(len(pair) // 2) * 2 + 1).all() and (pair[1::2] == -1).all()); s = md5(f'{out}/x.npy') == I['x_md5'] and md5(f'{out}/y.npy') == I['y_md5']; print('faults', bad, '| pairs right', p, '| md5s right', s); d = np.array(d); print('letter minus twin, grey, by layer:', np.round(d.mean(0), 1).tolist()); print('px of 254 and more under the ink', round(float(np.mean([(x[2 * k][:, y[2 * k] == 1] >= 254).mean() for k in range(len(I['rows']))])), 5)); print('its error of the mean:          ', np.round(d.std(0) / len(d) ** .5, 1).tolist()); sys.exit(0 if p and s and not any(bad.values()) else 1)


def same():
    """with the look left out the blocks laid down are join2's own make(), bit for bit; a bare block given as ink gives the twin itself"""
    M = Maker(); g = np.random.default_rng(7); ok = []
    for k in range(len(M.wins)):
        sd = M.shape(g)[0]; w = k; x0 = np.array(M.V[w][:, 300:428, 300:428]); q = tuple(M.q[w]); P, _ = M.cover(sd, np.random.default_rng(k), 24, (), cap=24); a, b, o = M.make(x0, q, sd, k, pieces=P, fine=1.); Ci, Li, Cb, Lb, _ = M.blocks(P, q, np.random.default_rng(k)); H = np.moveaxis(x0, 0, -1).astype(np.float32); ok.append((M.lay(H, Ci, Li, sd) == a).all() and (M.lay(H, Cb, Lb, sd) == b).all()); bl = M.blocks(P, None, np.random.default_rng(k)); r = None if bl is None else look(bl[2], bl[2], (bl[3] >= 0) & (sd < RIM), sd, x0, np.random.default_rng(1), bl[4]); ok.append('no room' if r is None else np.array_equal(r[0], r[1]))
    print('same as make(), and no step tells ink from bare:', ok); sys.exit(0 if all(v == 'no room' or v for v in ok) and any(v is True for v in ok[1::2]) else 1)


def scan():
    """every bare spot the maker hands out lies inside the label scan"""
    M = Maker(); Q = np.load(SCAN); g = np.random.default_rng(5); n = bad = 0; A = np.zeros((N, N), bool); A[40:90, 40:90] = True; w_ = set()
    for t in range(400):
        w = int(g.integers(len(M.wins)))
        try: v, y, x = M.bare_at(w, A, 0, g, N, ())
        except AssertionError: continue
        q = np.repeat(np.repeat(Q[M.wins[v]], 16, 0), 16, 1)[y + 40:y + 90, x + 40:x + 90]; n += 1; w_.add(v); bad += int((q == 0).mean() > .04)
    print('bare spots drawn', n, 'from', len(w_), 'windows; with more than 4 % outside the label scan:', bad); sys.exit(0 if n > 300 and not bad else 1)


def mock(d):
    """a ground out of 0139's own bare papyrus, for tests only"""
    M = Maker(); os.makedirs(d); g = np.random.default_rng(1); X, Y, R = [], [], []
    while len(X) < 12:
        w = int(g.integers(len(M.wins))); y, x = (int(v) * 4 for v in g.integers(0, 193, 2)); lo = M.low[w][y // 4:y // 4 + 64, x // 4:x // 4 + 64]
        if (lo == 255).mean() < .5: continue
        X.append(np.array(M.V[w][:, y:y + S, x:x + S])); Y.append(np.where(cv2.resize(lo, (S, S), interpolation=cv2.INTER_NEAREST) == 255, 0, 255).astype(np.uint8)); R.append((w, y, x))
    np.save(f'{d}/x.npy', np.array(X)); np.save(f'{d}/y.npy', np.array(Y)); np.save(f'{d}/src.npy', np.array(R)); print('mock ground', len(X))


if __name__ == '__main__': a = sys.argv; make(a[2], a[3], int(a[4]), int(a[5])) if a[1] == 'make' else check(a[2], a[3]) if a[1] == 'check' else scan() if a[1] == 'scan' else same() if a[1] == 'same' else mock(a[2])

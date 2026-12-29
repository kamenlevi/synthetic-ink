"""the painter lab made0211.py: new letters out of REAL 0139 ink on given bare papyrus, each with its bare twin, in Atra v11's form.
Maker: lab endless's join139.py / join2.py, unchanged and md5-pinned (cap 24, seams blended over 1 px). Mine: which outline lies where, their size, a depth taper for half of them, labels, twins, the count of used ink.
GROUND = a folder in v11's form (x.npy (n, 17, 256, 256) raw grey, y.npy (n, 256, 256) 0 bare / 255 unknown, src.npy); only its papyrus is painted on.
Out: x, y, pair, src, INFO.json. Crop 2k is a letter crop, 2k + 1 its twin: equal everywhere except inside the outlines and their 6 px rim. Labels: inside 1 (letter) or 0 (twin), rim 255, elsewhere the ground's own.
"""
import sys, os, json, hashlib, time
sys.path[:0] = ['LABS/endless/code']
import numpy as np, cv2
md5 = lambda f: hashlib.file_digest(open(f, 'rb'), 'md5').hexdigest(); stop = lambda t: sys.exit(f'REFUSED: {t}'); E = 'LABS/endless'
PIN = {f'{E}/code/join.py': 'c8aeb9adc27f21dfc46b651362b45a6f', f'{E}/code/join2.py': 'd4a3f1631fd527d0bced9622b75bf3ed', f'{E}/code/join139.py': 'fc5574bc7c78175f625ae2248015bd26'}
for f, m in PIN.items(): md5(f) == m or stop(f'{f} changed')
import join139 as J9, join2 as J2
S, N, RIM, G = 256, 128, 6, 240


class Maker(J2.Maker):
    """join2's maker on join139's bank: the same two lines as Maker139, which stands on join.py"""
    def __init__(s): super().__init__(J9.BANK); z = np.load(J9.BANK); f = {a: np.load(a, mmap_mode='r') for a in set(z['store'].astype(str))}; s.V = [f[a][b] for a, b in zip(z['store'].astype(str), z['srow'])]


def scale(x):
    """(median, quartile distance) of a crop's papyrus, as the bank has them for its windows"""
    p = (x > 0).all(0)[::4, ::4]; lo, md, hi = np.percentile(x[:, ::4, ::4][:, p], [25, 50, 75]); return float(md), float(max(hi - lo, 1))


def small(sd, f):
    """the outline f times as large, round the middle; papyrus is never resampled"""
    A = np.float32([[f, 0, (1 - f) * N / 2], [0, f, (1 - f) * N / 2]]); return J2.signed(cv2.warpAffine(sd.astype(np.float32), A, (N, N), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=99.) <= 0)


def spot(x, y, sd, g, taken):
    """a corner where the outline lies on papyrus without a hole, clear of the first letter; of 40 draws the one with the least 'unknown' papyrus under it"""
    R = sd < RIM + 1; full = (x > 0).all(0); best = None
    for _ in range(40):
        a, b = (int(v) for v in g.integers(0, S - N + 1, 2)); q = (slice(a, a + N), slice(b, b + N))
        if not full[q][R].all() or taken[q][R].any(): continue
        u = (y[q][R] == 255).mean()
        if best is None or u < best[0]: best = u, a, b
    return None if best is None else best[1:]


def make(gd, out, n, seed):
    X, Y, src = np.load(f'{gd}/x.npy', mmap_mode='r'), np.load(f'{gd}/y.npy', mmap_mode='r'), np.load(f'{gd}/src.npy', allow_pickle=False)
    set(np.unique(Y[:]).tolist()) <= {0, 255} or stop('the ground has px called ink'); os.path.exists(out) and stop(f'{out} exists')
    M = Maker(); os.makedirs(out); t0 = time.process_time(); g = np.random.default_rng([211139, seed]); order = np.concatenate([g.permutation(len(X)) for _ in range(3 * (n // len(X) + 1))]); use = np.zeros((M.n, G, G), np.uint16); rows, k, skipped = [], 0, 0
    x_ = np.lib.format.open_memmap(f'{out}/x.npy', 'w+', np.uint8, (2 * n, 17, S, S)); y_ = np.lib.format.open_memmap(f'{out}/y.npy', 'w+', np.uint8, (2 * n, S, S))
    for t, h in enumerate(order):
        if k == n: break
        H, L = np.array(X[h]), np.array(Y[h])
        if (H > 0).all(0).mean() < .5: skipped += 1; continue
        q = scale(H); a, b = H.copy(), H.copy(); la, lb = L.copy(), L.copy(); taken = np.zeros((S, S), bool); got = []
        for j in range(1 + int(g.random() < .5)):
            f = float(g.uniform(.7, 1.05)); sd = small(M.shape(g)[0], f)
            if (sd <= 0).sum() < 500: continue
            at = spot(H, L, sd, g, taken)
            if at is None: continue
            P, U = M.cover(sd, g, 24, (), cap=24)
            if U.sum() > .03 * (sd < RIM).sum(): continue
            z = (slice(at[0], at[0] + N), slice(at[1], at[1] + N)); hz = H[(slice(None),) + z]; i, c, o = M.make(hz, q, sd, [211, seed, t, j], pieces=P, fine=1.)
            if o['empty'] > .03 * (sd < RIM).sum(): continue
            taper = bool(g.random() < .5)          # 0211's next sheet begins 8 layers on: half of the letters leave the host's outer layers alone
            if taper: w = np.interp(np.arange(17), (0, 2, 12, 15), (0, 1, 1, 0))[:, None, None]; h0 = hz.astype(np.float32); i, c = (np.where(h0 == 0, 0, np.clip(np.rint(h0 + w * (v - h0)), 1, 255)).astype(np.uint8) for v in (i, c))
            R = sd < RIM; IN = (sd <= 0) & (o['label'] >= 0) & (o['label_bare'] >= 0)
            for v, w in ((a, i), (b, c)): v[(slice(None),) + z] = np.where(R, w, v[(slice(None),) + z])
            for v, w in ((la, 1), (lb, 0)): v[z] = np.where(IN, w, np.where(R, 255, v[z]))
            taken[z] |= sd < RIM + 8; got.append([int(v) for v in at] + [round(f, 3), taper, int(IN.sum())])
            for p, (d, yy, xx, fl, _) in enumerate(P):          # the ledger: which px of which donor letter
                ys, xs = np.nonzero((o['label'] == p) & (sd <= 0)); u, v = ys + yy, xs + xx; u, v = (G - 1 - u if fl & 1 else u), (G - 1 - v if fl & 2 else v); ok = (u >= 0) & (u < G) & (v >= 0) & (v < G); use[d][u[ok], v[ok]] += 1
        if not got: skipped += 1; continue
        x_[2 * k], x_[2 * k + 1], y_[2 * k], y_[2 * k + 1] = a, b, la, lb; rows.append((int(h), got)); k += 1
    k == n or stop(f'only {k} pairs found room')
    x_.flush(); y_.flush(); pair = np.full(2 * n, -1, np.int32); pair[::2] = np.arange(n) * 2 + 1; np.save(f'{out}/pair.npy', pair); np.save(f'{out}/src.npy', src[np.repeat([r[0] for r in rows], 2)])
    u = use[use > 0].astype(float); px = use.reshape(M.n, -1).sum(1).astype(float)
    info = dict(name=os.path.basename(out), what="letters joined from real 0139 ink on the ground's papyrus, each with its bare twin", pairs=n, letters=sum(len(r[1]) for r in rows), seed=seed, core_s=round(time.process_time() - t0), skipped=skipped, ink_px_used=int((use > 0).sum()), ink_px_there=int((M.sd <= 0).sum()), uses_mean=round(float(u.mean()), 2), uses_most=int(u.max()), equal_letters=round(float(px.sum() ** 2 / (px ** 2).sum()), 1), donor_letters=int((px > 0).sum()), donors=sorted({str(M.win[d]) for d in range(M.n) if px[d]}), grounds=gd, ground_x_md5=md5(f'{gd}/x.npy'), bank_md5=md5(J9.BANK), code_md5=md5(os.path.abspath(__file__)), pins=PIN, x_md5=md5(f'{out}/x.npy'), y_md5=md5(f'{out}/y.npy'), rows=rows)
    json.dump(info, open(f'{out}/INFO.json', 'w')); print(json.dumps({a: b for a, b in info.items() if a not in ('rows', 'donors', 'pins')}, indent=1))


def check(gd, out):
    """from the files alone"""
    X, Y = np.load(f'{gd}/x.npy', mmap_mode='r'), np.load(f'{gd}/y.npy', mmap_mode='r'); x, y, pair = (np.load(f'{out}/{f}.npy', mmap_mode='r') for f in ('x', 'y', 'pair')); I = json.load(open(f'{out}/INFO.json')); bad = dict(outside=0, twin_outside=0, holes=0, labels=0, inkless=0, twin_ink=0, same=0); d = []
    for k, (h, got) in enumerate(I['rows']):
        H, a, b, la, lb = X[h], x[2 * k], x[2 * k + 1], y[2 * k], y[2 * k + 1]; m = la == 1; near = cv2.dilate(m.astype(np.uint8), np.ones((17, 17), np.uint8)) > 0
        bad['outside'] += int(((a != H).any(0) & ~near).sum()); bad['twin_outside'] += int(((b != H).any(0) & ~near).sum()); bad['holes'] += int((((a == 0) != (H == 0)) | ((b == 0) != (H == 0))).sum()); bad['labels'] += int((m & (lb != 0)).sum() + (~m & (la != lb)).sum()); bad['inkless'] += int(not m.any()); bad['twin_ink'] += int((lb == 1).any()); bad['same'] += int((a == b).all()); d.append(a[:, m].mean(1) - b[:, m].mean(1))
    p = bool((pair[::2] == np.arange(len(pair) // 2) * 2 + 1).all() and (pair[1::2] == -1).all()); s = md5(f'{out}/x.npy') == I['x_md5'] and md5(f'{out}/y.npy') == I['y_md5']; print('faults', bad, '| pairs right', p, '| md5s right', s); print('letter minus twin, grey, by layer:', np.round(np.mean(d, 0), 1).tolist()); sys.exit(0 if p and s and not any(bad.values()) else 1)


def mock(d):
    """a ground out of 0139's own bare papyrus, for tests only"""
    M = Maker(); os.makedirs(d); g = np.random.default_rng(1); X, Y, R = [], [], []
    while len(X) < 12:
        w = int(g.integers(len(M.wins))); y, x = (int(v) * 4 for v in g.integers(0, 193, 2)); lo = M.low[w][y // 4:y // 4 + 64, x // 4:x // 4 + 64]
        if (lo == 255).mean() < .5: continue
        X.append(np.array(M.V[w][:, y:y + S, x:x + S])); Y.append(np.where(cv2.resize(lo, (S, S), interpolation=cv2.INTER_NEAREST) == 255, 0, 255).astype(np.uint8)); R.append((w, y, x))
    np.save(f'{d}/x.npy', np.array(X)); np.save(f'{d}/y.npy', np.array(Y)); np.save(f'{d}/src.npy', np.array(R)); print('mock ground', len(X))


if __name__ == '__main__': a = sys.argv; make(a[2], a[3], int(a[4]), int(a[5])) if a[1] == 'make' else check(a[2], a[3]) if a[1] == 'check' else mock(a[2])

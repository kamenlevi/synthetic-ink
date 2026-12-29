"""big.py (lab copy, 27 Dec 2026): the food of K128, the big lesson with made ink, by the judge's the test rulesaec061c. In each window ONE MADE STROKE and ONE TWIN laid the same way without ink; and 200 windows more on squares that never teach.
  big.py seats OUT              every window's place, its two outlines, which of them carries the ink, kind, strength, donor's roll, before any maker touches a px -> OUT/SEATS.npz, SQUARES.json
  big.py lay OUT MAKER.py I N   part I of N by the maker's lay() -> OUT/part_I.npz (repeatable; any N gives the same px); eighth OUT MAKER.py I N: every eighth window
  big.py join OUT MAKER.py N    -> OUT/v.npy, b.npy, kv.npy, kb.npy, PLACES.npz
  big.py list OUT MAKER.py U    -> OUT/LIST_U/: PLAN.npy, LOOK_kept.npy, LIST.json (U updates x 16: .40 made, every window at most once, .60 known rolls)
  big.py share OUT              how often a place of the scan is used, front, back and squares on the same papyrus counted as one ground
GROUND  PHerc 0826, 0358, 0813, squares that count, both sides, a third of the windows from each roll, half on turned backs; every voxel of a window under the test rules's height (masks.py; 10 voxels to spare); no outline where the final net's stored map says ink (level .5, 8 px round it). KEPT windows: squares wholly above the height, by lot
PAIR    a line through the window at any angle; on each side of it one piece of a real stroke (outline alone, from papyrus that may teach; for kept windows from the kept donors'), turned so that it runs along the line, mirrored or not, resized, bent. GAP px or more between the two. Both must hold CORE px in the taught inner 96 px, within a factor of 2 of each other. The places are fixed; then a coin says which of the two gets the ink
PLACE   the sheet found (maker7.face) under FACE of both outlines; the least used papyrus first; no place more than three times in all
LABEL   1 where the maker laid ink, 0 where it laid the twin, in both only px whose column really changed; everything untouched unknown"""
import os, sys, json, hashlib, importlib.util; os.environ['OMP_NUM_THREADS'] = '1'; sys.dont_write_bytecode = True
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, cv2; from scipy import ndimage as nd; import faces as F, masks as K; cv2.setNumThreads(1)
T, B, M, N0, NK, SPARE, KSPARE, GAP, FACE, CORE, EDGE, REACH, MOST = 128, 176, 24, 7168, 200, 800, 24, 18, .85, 450, 26, 14, 3; BASE = f'{H}/BASE4'; ROLLS = ('0826', '0358', '0813'); SEED = 128; inner = np.s_[M + 16:B - M - 16, M + 16:B - M - 16]; LEASTINK, LEASTBARE = 300, 150; CROSS = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
def md5(p):
    with open(p, 'rb') as f: return hashlib.file_digest(f, 'md5').hexdigest()
def pins(mk): d = os.path.dirname(os.path.abspath(mk)); return {f'{a}/{x}': md5(f'{a}/{x}') for a, _, fs in sorted(os.walk(d)) for x in sorted(fs) if x.endswith(('.py', '.json', '.npy', '.npz', '.txt')) and '__pycache__' not in a}
def kept_squares(Q): r = np.random.default_rng([SEED, 1]); return sorted(sum((r.choice([i for i, q in enumerate(Q) if q['roll'] == w and q['above']], n, False).tolist() for w, n in zip(ROLLS, (4, 1, 2))), []))
class Strokes:
    """pieces of the open real strokes, outline alone"""
    def __init__(s, kept=False):
        s.A = []; s.f = {}; D = np.load(f'{H}/{"KEPTDONOR" if kept else "DONOR"}.npz')
        for q in json.load(open(f'{BASE}/LIST.json'))['pools']:
            b = np.load(q['b'], mmap_mode='r'); z = np.load(q['b'].replace('_b.npy', '_p.npz')); w = z['mark_window']; m = D[q['name']]; pl, pm = z['place'], z['place_mark']; g = m[w[pm], (pl[:, 0].astype(int) + 64) // 16, (pl[:, 1].astype(int) + 64) // 16]; pl, pm = pl[g], pm[g]; e = np.r_[0, np.cumsum(np.bincount(pm, minlength=len(w)))]; k = np.flatnonzero(np.diff(e) > 0); s.f[q['name']] = md5(q['b'])
            if len(k): s.A.append((b, w, e, pl, k))
        s.n = np.array([len(a[4]) for a in s.A], float)
    def piece(s, r):
        """a stroke's own px [240, 240] round one of them"""
        p = int(r.choice(len(s.A), p=np.sqrt(s.n) / np.sqrt(s.n).sum())); b, w, e, pl, k = s.A[p]; m = int(r.choice(k)); y, x = pl[r.integers(e[m], e[m + 1])]; g = np.asarray(b[w[m], y + 16:y + 112, x + 16:x + 112]) == 1; q = np.argwhere(g); cy, cx = q[r.integers(len(q))] + (y + 16, x + 16); o = np.zeros((240, 240), np.uint8); a, c = max(cy - 120, 0), max(cx - 120, 0); u = np.asarray(b[w[m], a:cy + 120, c:cx + 120]) == 1; o[a - cy + 120:a - cy + 120 + u.shape[0], c - cx + 120:c - cx + 120 + u.shape[1]] = u; l = cv2.connectedComponents(o, connectivity=8)[1]; return (l == l[120, 120]), (p, int(w[m]), int(cy), int(cx))
def straight(o, r):
    """the piece turned so that it runs along x, bent, resized; its middle on the grid's -> bool [B, B], or None if it is too wide for half a window"""
    d = cv2.distanceTransform(o.astype(np.uint8), cv2.DIST_L2, 5)[60:180, 60:180].max() * 2; s = float(np.clip(r.uniform(22, 40) / d, .4, 1.25)); flip = r.random() < .5; best = []; q = np.argwhere(o)[::3] - 120.
    for a in r.permutation(np.arange(0, 180, 15)) + r.uniform(0, 15):
        t = np.deg2rad(a); y = (q[:, 0] * np.cos(t) - q[:, 1] * np.sin(t)) * s; x = (q[:, 0] * np.sin(t) + q[:, 1] * np.cos(t)) * s; k = np.abs(x) < 50; u = np.ptp(y[k]) if k.sum() > 30 else 999
        if u < 46: best.append((np.ptp(x[k]), a))
    if not best: return None
    n, a = max(best)
    if n < 60 and r.random() < .8: return None          # most pieces run through the taught field; a few are short
    t = np.deg2rad(a); y, x = np.indices((B, B)).astype(np.float32) - (B - 1) / 2; e = [cv2.resize(cv2.GaussianBlur(r.standard_normal((44, 44)).astype(np.float32), (0, 0), 3.5), (B, B), interpolation=cv2.INTER_CUBIC) for _ in 'yx']; e = [q / q.std() * r.uniform(1.5, 4) for q in e]; y, x = (y + e[0]) / s, (x + e[1]) / s; f = cv2.remap(o.astype(np.float32), (-y * np.sin(t) + x * np.cos(t) + 120).astype(np.float32), (y * np.cos(t) + x * np.sin(t) + 120).astype(np.float32), cv2.INTER_LINEAR) > .5; return f[::-1] if flip else f
def pair(S, r):
    """two pieces side by side -> outlines [2, B, B], where from; or None"""
    P = []; src = []
    for _ in range(40):
        o, w = S.piece(r); f = straight(o, r)
        if f is None: continue
        y = np.flatnonzero(f[:, 40:-40].any(1))
        if not len(y) or not 14 <= np.ptp(y) <= 50 or f[:, 40:-40].sum() < 700: continue
        P.append((f, y[0], y[-1])); src.append(w)
        if len(P) == 2: break
    if len(P) < 2: return None
    g = r.uniform(GAP + 2, GAP + 8); h = [b - a for _, a, b in P]; free = 116 - g - sum(h); shift = r.uniform(-1, 1) * min(max(free, 0) / 2, 10) + (h[0] - h[1]) / 2 * .8; mid = (B - 1) / 2 + shift; t = r.uniform(0, 2 * np.pi); y, x = np.indices((B, B)).astype(np.float32) - (B - 1) / 2; v, u = y * np.cos(t) - x * np.sin(t) + (B - 1) / 2, y * np.sin(t) + x * np.cos(t) + (B - 1) / 2; out = []
    for j, (f, a, b) in enumerate(P):
        d = (mid - g / 2 - b) if j == 0 else (mid + g / 2 - a); side = (v < mid - g / 2) if j == 0 else (v > mid + g / 2); o = cv2.remap(f.astype(np.float32), u.astype(np.float32), (v - d).astype(np.float32), cv2.INTER_LINEAR) > .5; o &= side; o[:EDGE] = o[B - EDGE:] = False; o[:, :EDGE] = o[:, B - EDGE:] = False; n, l, c, _ = cv2.connectedComponentsWithStats(o.astype(np.uint8), connectivity=4)
        if n < 2: return None
        out.append(l == 1 + c[1:, 4].argmax())
    n = [int((cv2.erode(o.astype(np.uint8), CROSS, iterations=2)[inner] > 0).sum()) for o in out]
    if min(n) < CORE or max(n) > 2 * min(n): return None
    if cv2.distanceTransform((~out[0]).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[out[1]].min() < GAP: return None
    return np.stack(out), src
def ground(Q, i, b): f = np.load(f'{H}/masks/{Q[i]["id"]}_{b}.npy') > 0; return f[0] & ~f[2], f[1], f[2]
def xyz(q): return np.load(f'{H}/masks/{q["id"]}_z.npy')
def tofront(q, b, y, x):
    """a px of the turned back -> the same px on the front"""
    return (y, x) if not b else (x, y) if q['way'] == 1 else (1183 - x, 1183 - y)
def groups(Q):
    """squares that share papyrus (points nearer than NEAR voxels) go together"""
    from scipy.spatial import cKDTree
    n = len(Q); X = [xyz(q)[::4, ::4].reshape(-1, 3) for q in Q]; Y = [cKDTree(xyz(q)[::2, ::2].reshape(-1, 3)) for q in Q]; root = list(range(n)); links = {i: [] for i in range(n)}
    def top(i):
        while root[i] != i: i = root[i]
        return i
    for i in range(n):
        for j in range(n):
            if i == j or Q[i]['roll'] != Q[j]['roll'] or (X[i].min(0) - NEAR > X[j].max(0)).any() or (X[j].min(0) - NEAR > X[i].max(0)).any(): continue
            if (Y[j].query(X[i], distance_upper_bound=NEAR + 4)[0] < NEAR + 4).any(): links[i].append(j); root[top(i)] = top(j)
    g = {}
    for i in range(n): g.setdefault(top(i), []).append(i)
    return list(g.values()), links
NEAR = 12
def carried(Q, u, frm, to):
    """uses on square frm's front, seen from square to's front"""
    from scipy.spatial import cKDTree
    a = xyz(Q[frm]).reshape(-1, 3); d, j = cKDTree(a).query(xyz(Q[to]).reshape(-1, 3), distance_upper_bound=NEAR); m = np.r_[u.reshape(296, 4, 296, 4).max((1, 3)).ravel(), 0]; return np.where(np.isfinite(d), m[np.minimum(j, len(a))], 0).reshape(296, 296).repeat(4, 0).repeat(4, 1).astype(np.uint16)
def seat_group(a):
    """all windows of squares on one papyrus, one square after the other; own random numbers for each square, so any number of workers gives the same"""
    todo, links = a; Q = K.squares(); own = {}; R = []; tried = 0; short = 0
    for i in sorted(todo):
        kept = todo[i][0][2]; S = seat_group.S[kept] = seat_group.S.get(kept) or Strokes(kept); r = np.random.default_rng([SEED, 2, i]); mine = np.zeros((1184, 1184), np.uint16); base = mine.copy()
        for j in links[i]:
            if j in own: base += carried(Q, own[j], j, i)
        for b, n, _ in [todo[i][j] for j in r.permutation(len(todo[i]))]:
            ok, low, said = ground(Q, i, b); turnb = lambda m: np.ascontiguousarray(F.side(m[None], Q[i], b)[0]).copy(); u = turnb(base + mine); u0 = u.copy(); low = low | bool(kept); box = lambda I, y, x, a, s: I[y + a + s, x + a + s] - I[y + a, x + a + s] - I[y + a + s, x + a] + I[y + a, x + a]; sums = lambda m: np.pad(m.astype(np.int64).cumsum(0).cumsum(1), ((1, 0), (1, 0))); D = sums(~low); C = sums(ok)
            for turn_ in range(n):
                best = None; want_ = .3 + 1.2 * float(u[::4, ::4][(ok & low)[::4, ::4]].mean())
                y0, x0 = r.integers(0, 1184 - B + 1, (2, 12000)); k = (box(D, y0, x0, M, T) == 0) & (box(C, y0, x0, 40, 96) >= .4 * 96 ** 2); y0, x0 = y0[k][:3000], x0[k][:3000]
                for t in range(48):
                    if t % 8 == 0:          # a new pair; before that the same one in its eight turns
                        p = None
                        while p is None: tried += 1; p = pair(S, r)
                    o, src = p; o = np.rot90(o, t % 4, axes=(1, 2)); o = np.ascontiguousarray(o[..., ::-1] if t % 8 > 3 else o); g = [np.argwhere(q) for q in o]; y, x = y0, x0
                    for few, want in ((25, .7), (250, FACE)):          # first a rough look at many places, then a fine one at those that are left
                        if not len(y): break
                        h = [q[::max(len(q) // few, 1)] for q in g]; s = np.stack([ok[y[:, None] + q[:, 0], x[:, None] + q[:, 1]].mean(1) for q in h]); e = np.concatenate(h); Y, X = y[:, None] + e[:, 0], x[:, None] + e[:, 1]; w = u[Y, X]; k = np.flatnonzero((s.min(0) >= want) & ~said[Y, X].any(1) & (w.max(1) < MOST)); k = k[np.argsort(w[k].mean(1), kind='stable')][:60]; y, x, s, w = y[k], x[k], s[:, k], w[k].mean(1)
                    if len(y):
                        j = int(w.argmin())
                        if best is None or w[j] < best[0]: best = (float(w[j]), o, src, int(y[j]), int(x[j]), s[:, j])
                        if best[0] < want_ or t >= 7: break
                if best is None: short += 1; continue
                w, o, src, y, x, s = best
                for q in o: a, c = np.nonzero(q); u[a + y, c + x] += 1
                if u.max() > MOST:          # a dot between the ones looked at
                    for q in o: a, c = np.nonzero(q); u[a + y, c + x] -= 1
                    short += 1; continue
                R.append((i, b, y, x, kept, o, src, s))
            d = u - u0; mine += np.ascontiguousarray(np.rot90(d, -Q[i]['way'])[:, ::-1]) if b else d
        own[i] = mine
    return R, tried, short
seat_group.S = {}
def usable(i): Q = K.squares(); m = np.load(f'{H}/masks/{Q[i]["id"]}_0.npy') > 0; return float((m[0] & (m[1] | Q[i]['above']) & ~m[2]).mean())
def seats(out, workers=2):
    from multiprocessing import Pool
    os.makedirs(out); Q = K.squares(); KS = kept_squares(Q); r = np.random.default_rng([SEED, 2]); todo = {}; G, links = groups(Q); near_kept = {j for i in KS for j in links[i]}; roll = np.array([q['roll'] for q in Q])
    def spread(I, n, w):
        """n windows over the squares I by weight, half of them turned"""
        w = np.array(w) / sum(w); a = np.floor(w * n / 2).astype(int); e = np.argsort(-(w * n / 2 - a), kind='stable'); a[e[:n // 2 - a.sum()]] += 1; return [(i, b, int(c)) for i, c in zip(I, a) for b in (0, 1) if c]
    for w, m in zip(ROLLS, (2468, 2466, 2466)): I = [i for i in range(len(Q)) if roll[i] == w and not Q[i]['above'] and i not in near_kept]; A = [usable(i) for i in I]; I, A = zip(*[(i, a) for i, a in zip(I, A) if a > .02]); [todo.setdefault(i, []).append((b, c, 0)) for i, b, c in spread(I, round(m * 1.1 / 2) * 2, A)]
    for w, m in zip(ROLLS, (76, 74, 74)): I = [i for i in KS if roll[i] == w]; [todo.setdefault(i, []).append((b, c, 1)) for i, b, c in spread(I, m, [1.] * len(I))]
    jobs = [({i: todo[i] for i in g if i in todo}, links) for g in G]; jobs = sorted([j for j in jobs if j[0]], key=lambda j: -sum(c for v in j[0].values() for _, c, _ in v))
    want = sum(c for j in jobs for v in j[0].values() for _, c, _ in v); got = []; print(len(jobs), 'groups,', want, 'windows', flush=True)
    with Pool(workers) as p:
        for g in p.imap_unordered(seat_group, jobs): got.append(g); print(sum(len(g[0]) for g in got), 'seats, given up', sum(g[2] for g in got), flush=True)
    import pickle; pickle.dump(got, open(f'{out}/raw.pkl', 'wb')); chosen(out, got, Q, KS, G, links, roll)
def again(out): import pickle; Q = K.squares(); G, links = groups(Q); chosen(out, pickle.load(open(f'{out}/raw.pkl', 'rb')), Q, kept_squares(Q), G, links, np.array([q['roll'] for q in Q]))
def chosen(out, got, Q, KS, G, links, roll):
    R = [q for g in sorted(got, key=lambda g: g[0][0][0] if g[0] else 0) for q in g[0]]; tried, short = (sum(g[k] for g in got) for k in (1, 2)); lot = np.random.default_rng([SEED, 3]); m = [N0 + SPARE, NK + KSPARE]; pick = []; print(f'{len(R)} seats found, {short} given up for want of free papyrus; groups of squares {len(G)}, the largest {max(map(len, G))}; kept squares {len(KS)}', flush=True)
    for kept in (0, 1):          # as many of each roll and side as there are, evenly; the surplus falls out by lot
        j = [k for k, q in enumerate(R) if q[4] == kept]; j = [j[k] for k in lot.permutation(len(j))]; cell = {}
        for k in j: cell.setdefault((roll[R[k][0]], R[k][1]), []).append(k)
        o = []; c = sorted(cell)
        while len(o) < m[kept] and any(cell.values()):
            for q in c: o += [cell[q].pop()] if cell[q] else []
        assert len(o) >= (N0, NK)[kept], f'only {len(o)} windows of {m[kept]}'; pick += o[:m[kept]]; m[kept] = min(m[kept], len(o))
    R = [R[k] for k in pick]; n = len(R); KP = np.array([q[4] for q in R]); spare = np.r_[np.arange(m[0]) >= N0, np.arange(m[1]) >= NK]; even = lambda c, v: lot.permutation(np.arange(c) % v); ink, first, kind = (np.concatenate([even(c, v) for c in m]) for v in (2, 2, 2)); donor = np.concatenate([lot.permutation(np.searchsorted(np.cumsum(w), (np.arange(c) + .5) / c)) for c, w in zip(m, ((.65, .05, .3), (.7, 0, .3)))]); st = np.empty(n)          # donors: shares by their number (0139, 0841, 0009B; lab ownink 15:42)
    for k in (0, 1):
        for q in (KP == 0, KP == 1): j = np.flatnonzero(q & (kind == k)); st[j] = lot.permutation((np.arange(len(j)) + lot.random(len(j))) / len(j)) * 2 / 3 + 1 / 3
    np.savez_compressed(f'{out}/SEATS.npz', square=np.array([q[0] for q in R]), back=np.array([q[1] for q in R]), corner=np.array([q[2:4] for q in R]), kept=KP, spare=spare, outline=np.packbits(np.stack([q[5] for q in R]), axis=3), ink=ink, first=first, kind=kind, donor=donor, strength=st.astype(np.float32), source=np.array([q[6] for q in R]), face=np.array([q[7] for q in R]), seed=SEED)
    json.dump(dict(program=md5(os.path.abspath(__file__)), masks=md5(H + '/masks.py'), filed='0aec061ce7f3456209c428778c0c37ca', donors=md5(H + '/DONOR.npz'), kept_donors=md5(H + '/KEPTDONOR.npz'), squares=[dict(q, kept=i in KS, on_the_same_papyrus=links[i]) for i, q in enumerate(Q)]), open(f'{out}/SQUARES.json', 'w'), indent=1); print(f'{n} windows; pairs tried a window {tried / n:.1f}; SEATS {md5(out + "/SEATS.npz")}', flush=True); share(out)
def share(out):
    z = np.load(f'{out}/SEATS.npz'); Q = K.squares(); O = np.unpackbits(z['outline'], axis=3)[..., :B] > 0; U = {}; hi = {r: 0 for r in ROLLS}; roll = np.array([q['roll'] for q in Q])
    for i, b, (y, x), o, k in zip(z['square'], z['back'], z['corner'], O, z['kept']):
        u = U.setdefault(int(i), np.zeros((1184, 1184), np.uint16)); a, e = np.nonzero(o.any(0)); a, e = tofront(Q[i], b, a + y, e + x); u[a, e] += 1
        if not k: h = xyz(Q[i])[..., 0]; c = [tofront(Q[i], b, p, q) for p in (y + M, y + M + T - 1) for q in (x + M, x + M + T - 1)]; a, e = zip(*c); hi[roll[i]] = max(hi[roll[i]], float(h[min(a) // 4:max(a) // 4 + 1, min(e) // 4:max(e) // 4 + 1].max()) + 8)
    _, links = groups(Q); most = 0; p = []
    for i in U:
        t = U[i].copy()
        for j in links[i]: t += carried(Q, U[j], j, i) if j in U else 0
        most = max(most, int(t.max())); p.append(U[i][U[i] > 0])
    p = np.concatenate(p); print(f'papyrus under strokes and twins {p.size * 9.362e-4 ** 2:.1f} cm2 (front and back one ground); a used dot carries {p.mean():.2f} layings, {np.mean(p == 1):.2f} of them one alone; with other squares on the same papyrus at most {most}; highest voxel of a teaching window {hi}'); A = O.sum((2, 3)); n = np.arange(len(A)); print('outline px', np.percentile(A, [5, 50, 95]).astype(int), '| ink side / twin side mean', A[n, z['ink']].mean().round(), A[n, 1 - z['ink']].mean().round(), '| teaching windows by roll, front and back', {r: [int(((roll[z['square']] == r) & (z['back'] == b) & (z['kept'] == 0)).sum()) for b in (0, 1)] for r in ROLLS}, '| kept', {r: int(((roll[z['square']] == r) & (z['kept'] == 1)).sum()) for r in ROLLS}); assert most <= MOST and all(hi[r] < K.LIM[r] for r in ROLLS), 'the test rules is broken'
def maker(f): sys.path.insert(0, os.path.dirname(os.path.abspath(f))); s = importlib.util.spec_from_file_location('maker_k128', f); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m.lay
def one(lay, G, o, c, first, kind, strength, donor, bank, seed):
    """G [17, B, B]; o [2, B, B]; c = which carries ink -> crop, label, what changed [2], laid [2]"""
    V = G; laid = [None, None]; ch = [None, None]; info = [None, None]; far = [nd.distance_transform_edt(~q) for q in o]
    for j in (first, 1 - first): tw = j != c; W, l, info[j] = lay(V.copy(), o[j].copy(), float(strength), 'ABC'[kind], np.random.default_rng([*seed, int(j)]), twin=tw, bank=bank, roll=donor); assert W.dtype == np.uint8 and W.shape == G.shape, 'form'; ch[j] = (W != V).any(0); assert not ch[j][far[j] > REACH].any(), 'the maker reaches farther than its margin'; assert not (l & ~o[j]).any(), 'laid outside the outline'; laid[j] = l & ch[j]; V = W          # an untouched px carries no label (the test rules, point 3), whatever the maker calls it
    L = np.full((B, B), 255, np.uint8); L[laid[1 - c]] = 0; L[laid[c]] = 1; L[(V == 0).any(0)] = 255; w = np.s_[M:M + T, M:M + T]; return V[(slice(None),) + w], L[w], np.stack(ch)[(slice(None),) + w], np.stack(laid)[(slice(None),) + w], info
DONORS = ('0139', '0841', '0009B')
def lay(out, mk, i, n, only=0):
    z = np.load(f'{out}/SEATS.npz'); z = {q: z[q] for q in z.files}; Q = K.squares(); g = maker(mk); ks = np.arange(len(z['ink'])); ks = ks[::8] if only else ks; ks = ks[np.argsort(z['square'][ks], kind='stable')]; ks = np.array_split(ks, n)[i]; R = {}; have = None
    for k in ks:
        s, b = int(z['square'][k]), int(z['back'][k])
        if have != s: assert md5(Q[s]['file']) == Q[s]['md5'], 'a square was changed'; A = F.load(Q[s]); have = s
        y, x = z['corner'][k]; G = np.ascontiguousarray(F.side(A, Q[s], b)[:, y:y + B, x:x + B]); o = np.unpackbits(z['outline'][k], axis=2)[..., :B] > 0; R[int(k)] = one(g, G, o, int(z['ink'][k]), int(z['first'][k]), int(z['kind'][k]), z['strength'][k], DONORS[z['donor'][k]], ('teach', 'kept')[z['kept'][k]], (SEED, 58, int(k)))
    ks = sorted(R); tag = 'eighth' if only else 'part'; f = f'{out}/{tag}_{i}'; np.savez(f + '.tmp.npz', k=ks, v=np.stack([R[k][0] for k in ks]), b=np.stack([R[k][1] for k in ks]), ch=np.packbits(np.stack([R[k][2] for k in ks]), axis=3), laid=np.packbits(np.stack([R[k][3] for k in ks]), axis=3), info=json.dumps([R[k][4] for k in ks], default=str), maker=json.dumps(pins(mk)), seats=md5(f'{out}/SEATS.npz')); os.replace(f + '.tmp.npz', f + '.npz'); print(f'{tag} {i} of {n}: {len(ks)} windows', flush=True)
def good(b): c = b[:, 16:112, 16:112]; return ((c == 1).sum((1, 2)) >= LEASTINK) & ((c == 0).sum((1, 2)) >= LEASTBARE)
def join(out, mk, n):
    z = np.load(f'{out}/SEATS.npz'); z = {q: z[q] for q in z.files}; m = len(z['ink']); b = np.empty((m, T, T), np.uint8); ch = np.empty((m, 2, T, T // 8), np.uint8); laid = ch.copy(); seen = np.zeros(m, int); V = np.lib.format.open_memmap(f'{out}/all.tmp.npy', 'w+', np.uint8, (m, 17, T, T)); sm = md5(f'{out}/SEATS.npz')
    for i in range(n): q = np.load(f'{out}/part_{i}.npz'); assert json.loads(str(q['maker'])) == pins(mk) and str(q['seats']) == sm, 'laid by another maker or on other seats'; k = q['k']; V[k] = q['v']; b[k], ch[k], laid[k] = q['b'], q['ch'], q['laid']; seen[k] += 1
    assert (seen == 1).all(), 'a part is missing'; ok = good(b); pick = []
    for kept, n0 in ((0, N0), (1, NK)): a = np.flatnonzero((z['kept'] == kept) & ok); assert len(a) >= .95 * n0, f'only {len(a)} good windows of {n0} (kept {kept})'; pick.append(a[:n0]); print(f'kept {kept}: {int(((z["kept"] == kept) & ~ok).sum())} windows with too little laid, spare ones step in')
    for a, f in zip(pick, ('', 'k')):
        w = np.lib.format.open_memmap(f'{out}/{f}v.npy', 'w+', np.uint8, (len(a), 17, T, T))
        for s in range(0, len(a), 256): w[s:s + 256] = V[a[s:s + 256]]
        w.flush(); np.save(f'{out}/{f}b.npy', b[a])
    a = np.concatenate(pick); print(f'{len(pick[0])} made windows: enough for {int(len(pick[0]) / 6.4)} updates', flush=True); np.savez_compressed(f'{out}/PLACES.npz', ch=ch[a], laid=laid[a], seat=a, **{q: z[q][a] for q in z if q != 'seed'}); del V; os.remove(f'{out}/all.tmp.npy'); print('joined', {f: md5(f'{out}/{f}') for f in ('v.npy', 'b.npy', 'kv.npy', 'kb.npy')}, flush=True)
def plan(U):
    """made rows 6.4 an update, every window at most once, rolls and sides as they come by lot; the other rows in BASE's own order"""
    O = np.load(f'{BASE}/PLAN.npy'); O = np.delete(O, np.load(f'{BASE}/BAD_ROWS.npy'), 0); made = round(.4 * 16 * U); nb = 16 * U - made; assert made <= N0 and nb <= len(O); r = np.random.default_rng([SEED, 5]); w = r.permutation(made); P = np.empty((16 * U, 8), np.int32); a = b = 0
    for k in range(U):
        m = round((k + 1) * made / U) - a; q = [(5, w[j], 0, 0, 0, w[j]) for j in range(a, a + m)] + [tuple(x) for x in O[b:b + 16 - m, :6].tolist()]; a += m; b += 16 - m; t = r.permutation(np.repeat(np.arange(8), 2))
        for j, e in enumerate(r.permutation(16)): P[16 * k + j] = (*q[e], t[e] // 2, t[e] % 2)
    assert a == made and b == nb; return P
def lists(out, mk, U):
    d = f'{out}/LIST_{U}'; os.makedirs(d, exist_ok=True); J = json.load(open(f'{BASE}/LIST.json')); P = plan(U); np.save(f'{d}/PLAN.npy', P); assert P[P[:, 0] == 5, 1].max() < len(np.load(f'{out}/b.npy', mmap_mode='r')); W = np.zeros((NK, 8), np.int32); W[:, 0] = 6; W[:, 1] = W[:, 5] = np.arange(NK); np.save(f'{d}/LOOK_kept.npy', W); D = dict(um=9.362, roll='PHerc 0826, 0358, 0813, squares by lot', holds_0211=False); pools = J['pools'] + [dict(name='made', v=f'{out}/v.npy', b=f'{out}/b.npy', group='made', **D), dict(name='kept', v=f'{out}/kv.npy', b=f'{out}/kb.npy', group='kept', **D)]; looks = J['looks'] + [dict(name='kept', rows=f'{d}/LOOK_kept.npy', guard=False)]; files = {p for q in pools for p in (q['v'], q['b'], q.get('black')) if p} | {f'{d}/PLAN.npy'} | {q['rows'] for q in looks}
    L = dict(name='K128', made=False, rule='the test rulesaec061ce7f3456209c428778c0c37ca; ' + md5(f'{H}/FILED_K128.md'), holds_0211=False, seed=SEED, updates=U, pools=pools, plan=f'{d}/PLAN.npy', looks=looks, base=md5(f'{BASE}/LIST.json'), seats=md5(f'{out}/SEATS.npz'), maker=pins(mk), code=md5(os.path.abspath(__file__)), md5={p: J['md5'].get(p) or md5(p) for p in sorted(files)}); json.dump(L, open(f'{d}/LIST.json', 'w'), indent=1); print('LIST', md5(f'{d}/LIST.json'), 'PLAN', md5(f'{d}/PLAN.npy'))
if __name__ == '__main__': a = sys.argv; dict(seats=lambda: seats(a[2], int(a[3]) if len(a) > 3 else 2), lay=lambda: lay(a[2], a[3], int(a[4]), int(a[5])), eighth=lambda: lay(a[2], a[3], int(a[4]), int(a[5]), 1), join=lambda: join(a[2], a[3], int(a[4])), list=lambda: lists(a[2], a[3], int(a[4])), share=lambda: share(a[2]), again=lambda: again(a[2]))[a[1]]()

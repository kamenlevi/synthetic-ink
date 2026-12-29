"""moved/maker.py: 0211's OWN INK, MOVED (the judge's the test rules. Whole pieces of stroke of PLACE_G and PLACE_B, raw grey, own depth, laid on 0211's bare papyrus below height 3,900; beside every one a twin: the same outline, blend and place, filled with bare papyrus of PLACE_G or PLACE_B.
  maker.py OUT PAIRS SEED PACK,PACK all|full     (PLACE_G,PLACE_B; the judge's folders under runon/child, each held to the md5s of its own INFO.json) v.npy (2 x PAIRS, 17, 128, 128), b.npy (0 bare, 1 ink, 255 unknown), PAIRS.npy (one row a pair, names in FIELDS), INFO.json; crop 2j = ink, 2j + 1 = its twin
THE PIECE     joined label ink of a strip (600 px or more: 38 pieces). With it comes the papyrus round it: full to 16 px, faded out from there to 24, faded also over 8 px towards papyrus that is closed and towards other ink. The label keeps the strip's own word where the piece is full; faded px are unknown, and so is a ring of 12 px beyond them.
THE PLACE     every px of the piece and its fade lies on the judge's class 1, allowed by ground.py; its ring, which teaches nothing, on open ground of class 1 or 2; and at least half of the crop's taught field is open ground; no two pairs with middles nearer than 48 voxels in the scan (96 where a place is found, else 72, else 48): a place carries one pair; and no point of the papyrus carries more than three strokes, bare twins not counted (the judge 17:02:51), counted in the scan, so also where two meshes show the same papyrus: a laid stroke ('all': the piece with its fade; 'full': its full part, all that is labelled) marks every cube of 2 voxels with its middle within 5.8 voxels of any of its points (every fourth px), so every point within 4 voxels, and a spot with one cube marked three times is refused. Of the places that keep the rules the one is taken (by lot among the three best) whose mean grey by layer is nearest to the papyrus round the stroke at home. No grey is changed.
DEPTH         mean grey by layer over the full part of the piece, and over the ground px it covers: the brightest layers may differ by one at most, for the stroke and for the twin; and must lie in layers 1 to 13. What doesn't fit is left out.
HOW OFTEN     pieces are dealt by their ink px, as the first child's even places are; each at least 8 times in 1,280; the largest pieces are laid first, for they find a place hardest"""
import os, sys, json, hashlib, time; os.environ.setdefault('OMP_NUM_THREADS', '1'); sys.dont_write_bytecode = True; import numpy as np, cv2; from scipy import ndimage as nd; from scipy.spatial import cKDTree; cv2.setNumThreads(1)
C = 'LABS/checks/work/runon/child'; G = 'DISK/Prizes/READERWORK11/INK0211_ground'; GR = 'DISK/Prizes/OURREADER_W/MOVED/GROUND.npz'; T, Z, RIM, FULL, END, RING, SOFT, SPACE = 128, 17, 16, 16, 24, 12, 8, (96., 72., 48.); md5 = lambda p: hashlib.file_digest(open(p, 'rb'), 'md5').hexdigest()
def pinned(packs): return {f'{n}/{f}': json.load(open(f'{C}/{n}/INFO.json'))['md5'][f] for n in packs for f in ('v.npy', 'b0.npy', 'names.json')}
FIELDS = ('piece', 'strip', 'src_y', 'src_x', 'ground', 'off_y', 'off_x', 'twin_strip', 'twin_y', 'twin_x', 'ink_px', 'layer_ink', 'layer_ground', 'layer_twin'); edt = lambda m: cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
class Strip:
    """a pack's windows laid back on their strip; closed px are 0 in all layers and unknown"""
    def __init__(s, n):
        v, b, N = np.load(f'{C}/{n}/v.npy', mmap_mode='r'), np.load(f'{C}/{n}/b0.npy'), json.load(open(f'{C}/{n}/names.json')); s.y0 = min(q['y0'] for q in N) - T; s.x0 = min(q['x0'] for q in N) - T; h, w = max(q['y0'] for q in N) + 1024 + T - s.y0, max(q['x0'] for q in N) + 1024 + T - s.x0; s.v, s.b = np.zeros((Z, h, w), np.uint8), np.full((h, w), 255, np.uint8)
        for i, q in enumerate(N): c = np.s_[q['y0'] - s.y0:q['y0'] - s.y0 + 1024, q['x0'] - s.x0:q['x0'] - s.x0 + 1024]; a = np.asarray(v[i]); np.maximum(s.v[(slice(None),) + c], a, out=s.v[(slice(None),) + c]); np.minimum(s.b[c], b[i], out=s.b[c])          # the windows overlap; where two show a px they show the same one
        s.open = (s.v != 0).any(0); s.b[~s.open] = 255; s.name = n
class Piece:
    def __init__(s, S, k, l, box, i):
        p = 110; y0, y1, x0, x1 = max(box[0].start - p, 0), min(box[0].stop + p, l.shape[0]), max(box[1].start - p, 0), min(box[1].stop + p, l.shape[1]); s.y, s.x, s.strip, s.no = y0, x0, i, k; K = l[y0:y1, x0:x1] == k; L, O = S.b[y0:y1, x0:x1], S.open[y0:y1, x0:x1]; o = (L == 1) & ~K; d = edt(~K); e = edt(~o) if o.any() else np.full(K.shape, 1e4, np.float32)
        s.a = np.minimum(np.minimum(np.interp(d, (FULL, END), (1, 0)), np.clip(edt(np.pad(O, 1))[1:-1, 1:-1] / SOFT, 0, 1)), np.clip((e - d) / SOFT, 0, 1)).astype(np.float32); s.l = np.where(s.a >= 1, L, 255).astype(np.uint8); s.ink = np.argwhere((s.l == 1) & K); s.n = len(s.ink); r = O & (L == 0) & (d > 30) & (d < 110); r = r if r.sum() > 800 else O & (s.a >= 1) & (L != 1); s.round = S.v[:, y0:y1, x0:x1][:, r].astype(np.float32).mean(1)
    def seen(s, y, x):
        """what a crop with its corner at strip px (y, x) sees of the piece: weight, label"""
        a, l = np.zeros((T, T), np.float32), np.full((T, T), 255, np.uint8); u, v = max(y, s.y), max(x, s.x); p, q = min(y + T, s.y + s.a.shape[0]), min(x + T, s.x + s.a.shape[1])
        if p > u and q > v: a[u - y:p - y, v - x:q - x] = s.a[u - s.y:p - s.y, v - s.x:q - s.x]; l[u - y:p - y, v - x:q - x] = s.l[u - s.y:p - s.y, v - s.x:q - s.x]
        return a, l
def pieces(S):
    P = []
    for i, s in enumerate(S):
        l, n = nd.label(s.b == 1)
        for k, box in enumerate(nd.find_objects(l), 1):
            if (l[box] == k).sum() >= 600: P.append(Piece(s, k, l, box, i))
    return P
def inner(m): return m[RIM:-RIM, RIM:-RIM]
def lay(g, gl, v, a, l):
    """ground crop (17, T, T) and its label, papyrus to lay on, its weight and label -> crop, label"""
    o = (g != 0).any(0); x = np.where(a > 0, np.rint(a * v.astype(np.float32) + (1 - a) * g.astype(np.float32)), g).astype(np.uint8); assert o[a > 0].all(); y = np.where(a >= 1, l, np.where(edt(a <= 0) <= RING, 255, gl)).astype(np.uint8); y[(a > 0) & (a < 1)] = 255; y[~o] = 255; return x, y
class Ground:
    def __init__(s):
        z = np.load(GR); s.x, s.y = np.load(f'{G}/x.npy', mmap_mode='r'), np.load(f'{G}/y.npy'); s.A = np.unpackbits(z['allow'], axis=2).astype(bool); s.one = s.A & (s.y == 0); s.at = z['at']; s.src = z['src']; w = s.one.mean((1, 2)); s.go = np.flatnonzero(w > .03); s.low = {}; s.cubes()
        q = lambda m: m[s.go].reshape(len(s.go), 64, 4, 64, 4); s.f = [np.fft.rfft2(1 - q(m).all((2, 4)).astype(np.float32)).astype(np.complex64) for m in (s.one, s.A)]; i = np.pad(np.cumsum(np.cumsum(q(s.A).mean((2, 4), dtype=np.float32), 1), 2), ((0, 0), (1, 0), (1, 0))); s.full = np.stack([[(i[:, y + 28, x + 28] - i[:, y + 4, x + 28] - i[:, y + 28, x + 4] + i[:, y + 4, x + 4]) / 576 for x in range(33)] for y in range(33)]).transpose(2, 0, 1) >= .5; m = s.at[s.go][:, 16:49, 16:49]; s.full &= np.isfinite(m).all(-1); s.mid = m
    def spots(s, k, ring):
        """every corner (blocks of 4 px, 0 to 32) of every ground crop where no block of the outline k (32, 32) touches anything but allowed class 1, and no block of its ring anything but open allowed ground -> rows of crop, y, x"""
        K = np.zeros((2, 64, 64), np.float32); K[0, :32, :32] = k; K[1, :32, :32] = ring; k = np.conj(np.fft.rfft2(K)).astype(np.complex64); c = np.fft.irfft2(s.f[0] * k[0] + s.f[1] * k[1], s=(64, 64))[:, :33, :33]; return np.argwhere((c < .5) & s.full)
    def cubes(s):
        a = s.at[s.go]; ok = np.isfinite(a).all(-1); q = np.floor(np.where(ok[..., None], a, 0) / 2).astype(np.int64); assert q.min() >= 0 and q.max() < 65536; key = (q[..., 0] * 65536 + q[..., 1]) * 65536 + q[..., 2]; key[~ok] = -1; u, inv = np.unique(key, return_inverse=True); s.cube = inv.reshape(key.shape); s.count = np.zeros(len(u), np.int32); s.count[0] = 99 if u[0] == -1 else 0; c = np.stack([u // 65536 ** 2, u // 65536 % 65536, u % 65536], 1) * 2. + 1; c[u < 0] = -1e6; s.tree = cKDTree(c)          # where the scan point isn't known nothing may lie
    def carries(s, g, oy, ox, k): return s.count[s.cube[g, oy // 4:oy // 4 + 32, ox // 4:ox // 4 + 32][k]].max()
    def mark(s, g, oy, ox, k): p = s.at[s.go[g]][oy // 4:oy // 4 + 32, ox // 4:ox // 4 + 32][k]; s.count[np.unique(np.concatenate([np.array(v, int) for v in s.tree.query_ball_point(p, 5.8)]))] += 1
    def mean(s, i):
        """grey by layer of blocks of 4 px; and which blocks are class 1 throughout"""
        if i not in s.low: s.low[i] = np.asarray(s.x[i]).reshape(Z, 64, 4, 64, 4).mean((2, 4), dtype=np.float32)
        return s.low[i]
    def cut(s, i, y, x): c = np.s_[y:y + T, x:x + T]; o = s.A[i][c]; return np.where(o, np.asarray(s.x[i][(slice(None),) + c]), 0).astype(np.uint8), np.where(o, s.y[i][c], 255).astype(np.uint8)
def small(m): return m.reshape(32, 4, 32, 4)
def donors(S, a):
    """corners (every 4 px) at which the whole outline lies on bare, open papyrus of a strip"""
    k = small(a > 0).any((1, 3)).astype(np.float32); o = []
    for i, s in enumerate(S):
        m = cv2.matchTemplate(s.quarter, k, cv2.TM_CCORR); y, x = np.nonzero(m >= k.sum() - .5); o.append(np.c_[np.full(len(y), i), y * 4, x * 4])
    return np.concatenate(o)
def prof(v, m): return v[:, m].astype(np.float32).mean(1)
def make(out, pairs, seed, packs, count):
    assert count in ('all', 'full')
    t0 = time.time(); PIN = pinned(packs); assert all(md5(f'{C}/{p}') == m for p, m in PIN.items()), 'a pack changed'; S = [Strip(n) for n in packs]; P = pieces(S); W = Ground(); r = np.random.default_rng([seed, 319]); assert len(P) == sum(json.load(open(f'{C}/{n}/INFO.json'))['pieces_of_ink'] for n in packs), len(P)
    for s in S: h, w = (v // 4 * 4 for v in s.b.shape); b = (s.b == 0)[:h, :w].reshape(h // 4, 4, w // 4, 4).all((1, 3)); s.quarter = b.astype(np.float32); s.low = s.v[:, :h, :w].reshape(Z, h // 4, 4, w // 4, 4).mean((2, 4), dtype=np.float32)
    n = np.array([p.n for p in P], float); want = np.maximum(n / n.sum() * pairs, 8 * pairs / 1280); want = want / want.sum() * pairs; deal = np.zeros(len(P)); os.makedirs(out); X, Y = (np.lib.format.open_memmap(f'{out}/{f}.npy', 'w+', np.uint8, (2 * pairs,) + q) for f, q in (('v', (Z, T, T)), ('b', (T, T)))); R, M, lost = [], [], dict(no_ink=0, no_twin=0, no_place=0, layer=0); shut = np.zeros(len(P), int)
    while len(R) < pairs:
        k = next((int(q) for q in np.argsort(-n) if shut[q] < 25 and deal[q] < want[q]), -1); k = k if k >= 0 else int(np.argmax(np.where(shut < 25, want - deal, -1e9))); p = P[k]; assert shut[k] < 25, 'no piece finds a place any more'; s = S[p.strip]; ok = False
        for _ in range(20):
            y, x = p.ink[r.integers(p.n)]; y, x = int(p.y + y - r.integers(24, 104)), int(p.x + x - r.integers(24, 104)); a, l = p.seen(y, x); f = a >= 1; ink = int((inner(l) == 1).sum())
            if ink >= min(500, .4 * p.n): ok = True; break
        if not ok: lost['no_ink'] += 1; shut[k] += 1; continue
        v = np.zeros((Z, T, T), np.uint8); u, w = max(y, 0), max(x, 0); q = s.v[:, u:y + T, w:x + T]; v[:, u - y:u - y + q.shape[1], w - x:w - x + q.shape[2]] = q; top = int(prof(v, f).argmax())
        if not 1 <= top <= 13: lost['layer'] += 1; shut[k] += 1; continue
        D = donors(S, a)
        if not len(D): lost['no_twin'] += 1; shut[k] += 1; continue
        wide = edt(a <= 0) <= RING + .01; q4 = small(f).mean((1, 3)); q4 /= q4.sum(); good = []; near = 1e10; tree = cKDTree(np.array(M)) if M else None
        foot = small(a > 0).any((1, 3)); under = foot if count == 'all' else small(f).any((1, 3)); Q = W.spots(foot.astype(np.float32), small(wide).any((1, 3)).astype(np.float32))
        if len(Q):
            m = W.mid[Q[:, 0], Q[:, 1], Q[:, 2]]; d = tree.query(m)[0] if tree is not None else np.full(len(Q), 1e9)
            for space in SPACE:
                c = np.flatnonzero((d >= space) & (d < near)); near = space
                tried = 0
                for e in r.permutation(c)[:6000]:
                    i, oy, ox = int(W.go[Q[e, 0]]), int(4 * Q[e, 1]), int(4 * Q[e, 2])
                    if W.carries(int(Q[e, 0]), oy, ox, under) >= 3: continue
                    tried += 1
                    if tried > 300: break
                    z = (W.mean(i)[:, oy // 4:oy // 4 + 32, ox // 4:ox // 4 + 32] * q4).sum((1, 2)); g = int(z.argmax())
                    if abs(g - top) <= 1: good.append((float(abs(z - p.round).mean()), i, oy, ox, g, m[e], int(Q[e, 0])))
                    if len(good) == 25: break
                if len(good) >= 5: break
        if not good: lost['no_place'] += 1; shut[k] += 1; continue
        good.sort(key=lambda e: e[0]); _, i, oy, ox, g, m, gi = good[int(r.integers(min(3, len(good))))]; E = []
        for j in r.permutation(len(D))[:80]:
            b, dy, dx = map(int, D[j]); e = (S[b].low[:, dy // 4:dy // 4 + 32, dx // 4:dx // 4 + 32] * q4).sum((1, 2))
            if abs(int(e.argmax()) - g) <= 1: E.append((float(abs(e - p.round).mean()), b, dy, dx))
        if not E: lost['no_twin'] += 1; shut[k] += 1; continue
        E.sort(); _, b, dy, dx = E[int(r.integers(min(5, len(E))))]; dv = S[b].v[:, dy:dy + T, dx:dx + T]; dt = int(prof(dv, f).argmax()); gv, gl = W.cut(i, oy, ox); g = int(prof(gv, f).argmax())
        if abs(g - top) > 1 or abs(dt - g) > 1: shut[k] += 1; continue          # counted again px by px
        j = len(R); X[2 * j], Y[2 * j] = lay(gv, gl, v, a, l); X[2 * j + 1], Y[2 * j + 1] = lay(gv, gl, dv, a, np.zeros((T, T), np.uint8)); ink = int((inner(Y[2 * j]) == 1).sum()); assert ink > 0 and not (Y[2 * j + 1] == 1).any(); R.append((k, p.strip, y + s.y0, x + s.x0, i, oy, ox, b, dy + S[b].y0, dx + S[b].x0, ink, top, g, dt)); M.append(m); W.mark(gi, oy, ox, under); deal[k] += 1; shut[k] = 0
        if len(R) % 100 == 0: print(len(R), f'pairs, {time.time() - t0:.0f} s', lost, flush=True)
    X.flush(); Y.flush(); R = np.array(R, np.int32); np.save(f'{out}/PAIRS.npy', R); np.save(f'{out}/MIDDLES.npy', np.array(M, np.float32)); c = np.bincount(R[:, 0], minlength=len(P)); import resource
    I = dict(name='moved', rule='319 8eb535ecc4cd1b11774e5bc932a06a06', pairs=pairs, count=count, seed=seed, fields=FIELDS, pieces=[dict(no=k, strip=S[p.strip].name, y=int(p.y + p.ink[:, 0].min() + S[p.strip].y0), x=int(p.x + p.ink[:, 1].min() + S[p.strip].x0), h=int(np.ptp(p.ink[:, 0]) + 1), w=int(np.ptp(p.ink[:, 1]) + 1), ink_px=p.n, laid=int(c[k])) for k, p in enumerate(P)], ground_pieces=len({W.src[i].split('|')[0] for i in R[:, 4]}), ground_crops=len(set(R[:, 4].tolist())), left_out=lost, md5={f: md5(f'{out}/{f}') for f in ('v.npy', 'b.npy', 'PAIRS.npy', 'MIDDLES.npy')}, sources=PIN, ground=md5(GR), code=md5(os.path.abspath(__file__)), px=[int((np.asarray(Y[j::2])[:, RIM:-RIM, RIM:-RIM] == q).sum()) for j in (0, 1) for q in (0, 1, 255)]); json.dump(I, open(f'{out}/INFO.json', 'w'), indent=1)
    print(pairs, 'pairs on', I['ground_pieces'], 'pieces of ground;', 'pieces of stroke laid', c.min(), 'to', c.max(), 'times;', 'px bare, ink, unknown: with ink', I['px'][:3], 'twins', I['px'][3:], lost, f'{time.time() - t0:.0f} s, {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30:.2f} GB', I['md5'])
if __name__ == '__main__': make(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4].split(','), sys.argv[5])

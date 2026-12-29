"""moved/maker_u.py: the judge's THIRD BRANCH (23 Dec 19:20): as maker.py, but ALL NEW GROUND IS UNKNOWN in the label, in stroke and twin crops alike, so no px of it teaches; only the twin's patch is held to LIMIT and balance, the ground is still the nearest of up to 600. THE REST AS maker.py: 0211's OWN INK, MOVED (the judge's the test rules. Whole pieces of stroke of PLACE_G and PLACE_B, raw grey, own depth, laid on 0211's bare papyrus below height 3,900; beside every one a twin: the same outline, blend and place, filled with bare papyrus of PLACE_G or PLACE_B.
  maker.py OUT PAIRS SEED PACK,PACK all|full LIMIT     (PLACE_G,PLACE_B; the judge's folders under runon/child, each held to the md5s of its own INFO.json) v.npy (2 x PAIRS, 17, 128, 128), b.npy (0 bare, 1 ink, 255 unknown), PAIRS.npy (one row a pair, names in FIELDS), INFO.json; crop 2j = ink, 2j + 1 = its twin
THE PIECE     joined label ink of a strip (600 px or more: 38 pieces). With it comes the papyrus round it: full to 16 px, faded out from there to 24, faded also over 8 px towards papyrus that is closed and towards other ink. The label keeps the strip's own word where the piece is full; faded px are unknown, and so is a ring of 12 px beyond them.
THE PLACE     every px of the piece and its fade lies on the judge's class 1, allowed by ground.py; its ring, which teaches nothing, on open ground of class 1 or 2; and at least half of the crop's taught field is open ground; no two pairs with middles nearer than 48 voxels in the scan (96 where a place is found, else 72, else 48): a place carries one pair; and no point of the papyrus carries more than three strokes, bare twins not counted (the judge 17:02:51), counted in the scan, so also where two meshes show the same papyrus: a laid stroke ('all': the piece with its fade; 'full': its full part, all that is labelled) marks every cube of 2 voxels with its middle within 5.8 voxels of any of its points (every fourth px), so every point within 4 voxels, and a spot with one cube marked three times is refused. 
THE CHOICE    (lab ownink 18:53, the judge 18:57, 23 Dec: the first sets took ground and twins that were 8 to 22 grey brighter behind the sheet than the strokes' own papyrus, so 'dark behind the sheet' meant ink.) Of up to 600 places by lot that keep the rules THE NEAREST is taken by one measure and nothing else: mean over the 16 layers of the difference in mean grey, plus ten times that in grain (mean difference of a px from the 5 x 5 px round it), between the papyrus round the stroke AT HOME (open, not ink, 5 to 60 px from the ink, in the crop's window) and the ground in sight round the piece (26 to 60 px from the ink). The twin's patch: the nearest by the same measure, over the px under the piece, of up to 400 by lot from the stroke's own strip; no block of a strip serves more than 20 twins. Farther than LIMIT: no place. No grey is changed, no net is asked.
THE BALANCE   (the judge 19:16, 23 Dec: ground and twin less the strokes' own surroundings, SIGNED, layers 10 to 15, must be within 3 grey on average, within 6 in every layer.) The sum of the signed gaps so far is kept, layer by layer of 10 to 15, for ground and twin apart; to the measure of a place is added the mean over these six layers of |sum so far + this gap|, so that after bright ground dark ground is taken and the other way round; and a pair is refused if it leaves one of the six sums farther from 0 than 1 grey a pair (60 in all at the start) and farther than it was. The pieces take turns (the one that lacks the largest part of its share is next), so that strokes with light and dark surroundings balance each other
ENOUGH        a piece that fails twelve times running gets no more; when none is left the set ends with the pairs it has
DEPTH         mean grey by layer over the full part of the piece, and over the ground px it covers: the brightest layers may differ by one at most, for the stroke and for the twin; and must lie in layers 1 to 13. What doesn't fit is left out.
THE TWIN      bare papyrus of the stroke's OWN strip wherever one place of it fits, else of any strip: else the strip itself would tell ink from bare (my skeptic, 23 Dec 18:17: 306 of 323 strokes of PLACE_B had a twin of PLACE_A)
HOW OFTEN     pieces are dealt by their ink px, as the first child's even places are; each at least 8 times in 1,280"""
import os, sys, json, hashlib, time; os.environ.setdefault('OMP_NUM_THREADS', '1'); sys.dont_write_bytecode = True; import numpy as np, cv2; from scipy import ndimage as nd; from scipy.spatial import cKDTree; cv2.setNumThreads(1)
C = 'LABS/checks/work/runon/child'; G = 'DISK/Prizes/READERWORK11/INK0211_ground'; GR = 'DISK/Prizes/OURREADER_W/MOVED/GROUND.npz'; T, Z, RIM, FULL, END, RING, SOFT, SPACE = 128, 17, 16, 16, 24, 12, 8, (96., 72., 48.); md5 = lambda p: hashlib.file_digest(open(p, 'rb'), 'md5').hexdigest()
tex = lambda v: np.stack([abs(z - cv2.blur(z, (5, 5))) for z in v[:16].astype(np.float32)])
blocks = lambda a: a.reshape(a.shape[:-2] + (a.shape[-2] // 4, 4, a.shape[-1] // 4, 4))
def maps(v): return np.stack([blocks(v[:16]).mean((-3, -1), dtype=np.float32), blocks(tex(v)).mean((-3, -1))])          # grey and grain of blocks of 4 px: (2, 16, h, w)
def apart(a, b): d = abs(a - b).mean(-1); return d[..., 0] + 10 * d[..., 1]          # (..., 2, 16) against (2, 16)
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
        if i not in s.low: x = np.where(s.A[i], np.asarray(s.x[i]), 0); s.low[i] = maps(x), blocks(edt(np.pad(s.A[i], 1))[1:-1, 1:-1] > 3).all((1, 3)).astype(np.float32), np.asarray(x[16]).reshape(64, 4, 64, 4).mean((1, 3), dtype=np.float32)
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
def make(out, pairs, seed, packs, count, limit):
    assert count in ('all', 'full')
    t0 = time.time(); PIN = pinned(packs); assert all(md5(f'{C}/{p}') == m for p, m in PIN.items()), 'a pack changed'; S = [Strip(n) for n in packs]; P = pieces(S); W = Ground(); r = np.random.default_rng([seed, 319]); assert len(P) == sum(json.load(open(f'{C}/{n}/INFO.json'))['pieces_of_ink'] for n in packs), len(P)
    for s in S: h, w = (v // 4 * 4 for v in s.b.shape); b = (s.b == 0)[:h, :w].reshape(h // 4, 4, w // 4, 4).all((1, 3)); s.quarter = b.astype(np.float32); s.maps = maps(s.v[:, :h, :w]); s.used = np.zeros(b.shape, np.int16)
    n = np.array([p.n for p in P], float); want = np.maximum(n / n.sum() * pairs, 8 * pairs / 1280); want = want / want.sum() * pairs; deal = np.zeros(len(P)); os.makedirs(out); X, Y = (np.lib.format.open_memmap(f'{out}/{f}.npy', 'w+', np.uint8, (2 * pairs,) + q) for f, q in (('v', (Z, T, T)), ('b', (T, T)))); R, M, GAP, SUM, lost = [], [], [], np.zeros((2, 6)), dict(balance=0, no_ink=0, no_twin=0, no_place=0, layer=0, no_home=0, far=0, twin_far=0); shut = np.zeros(len(P), int)
    while len(R) < pairs:
        k = int(np.argmax(np.where(shut < 12, (want - deal) / want, -1e9))); p = P[k]
        if shut[k] >= 12: break
        s = S[p.strip]; ok = False
        for _ in range(20):
            y, x = p.ink[r.integers(p.n)]; y, x = int(p.y + y - r.integers(24, 104)), int(p.x + x - r.integers(24, 104)); a, l = p.seen(y, x); f = a >= 1; ink = int((inner(l) == 1).sum())
            if ink >= min(500, .4 * p.n): ok = True; break
        if not ok: lost['no_ink'] += 1; shut[k] += 1; continue
        v = np.zeros((Z, T, T), np.uint8); u, w = max(y, 0), max(x, 0); q = s.v[:, u:y + T, w:x + T]; v[:, u - y:u - y + q.shape[1], w - x:w - x + q.shape[2]] = q; top = int(prof(v, f).argmax())
        if not 1 <= top <= 13: lost['layer'] += 1; shut[k] += 1; continue
        hb = np.full((T, T), 255, np.uint8); hb[u - y:u - y + q.shape[1], w - x:w - x + q.shape[2]] = s.b[u:y + T, w:x + T]; near_ink = np.argwhere(l == 1); di = edt(l != 1); home = (edt(hb != 1) > 5) & (di < 60) & (edt(np.pad((v != 0).any(0), 1))[1:-1, 1:-1] > 3)
        if home.sum() < 300: lost['no_home'] += 1; shut[k] += 1; continue
        H = np.stack([v[:16][:, home].mean(1, dtype=np.float32), tex(v)[:, home].mean(1)]); D = donors(S, a)
        if not len(D): lost['no_twin'] += 1; shut[k] += 1; continue
        wide = edt(a <= 0) <= RING + .01; q4 = small(f).mean((1, 3)); q4 /= q4.sum(); sight = small((di > 26) & (di < 60)).all((1, 3)).astype(np.float32); good = []; near = 1e10; tree = cKDTree(np.array(M)) if M else None
        foot = small(a > 0).any((1, 3)); under = foot if count == 'all' else small(f).any((1, 3)); Q = W.spots(foot.astype(np.float32), small(wide).any((1, 3)).astype(np.float32))
        if len(Q):
            m = W.mid[Q[:, 0], Q[:, 1], Q[:, 2]]; d = tree.query(m)[0] if tree is not None else np.full(len(Q), 1e9)
            c = np.flatnonzero(d >= SPACE[-1]); tried = 0
            for e in r.permutation(c)[:12000]:
                gi, oy, ox = int(Q[e, 0]), int(4 * Q[e, 1]), int(4 * Q[e, 2])
                if W.carries(gi, oy, ox, under) >= 3: continue
                tried += 1
                if tried > 600: break
                i = int(W.go[gi]); M_, o_, _ = W.mean(i); w_ = o_[oy // 4:oy // 4 + 32, ox // 4:ox // 4 + 32] * sight; t_ = w_.sum()
                if t_ < 12: continue
                M_ = M_[:, :, oy // 4:oy // 4 + 32, ox // 4:ox // 4 + 32]; g = int((M_[0] * q4).sum((1, 2)).argmax())
                if abs(g - top) <= 1: q_ = (M_ * w_).sum((2, 3)) / t_; f_ = float(apart(q_, H)); s_ = (q_ - H)[0, 10:16]; good.append((f_, i, oy, ox, g, m[e], gi, f_, s_))
        if not good: lost['far'] += 1; shut[k] += 1; continue
        _, i, oy, ox, g, m, gi, far, s0 = min(good, key=lambda e: e[0]); E = []; room = max(60, len(R) + 1); worse = lambda t, x: ((abs(SUM[t] + x) > room) & (abs(SUM[t] + x) > abs(SUM[t]))).any()
        own = r.permutation(np.flatnonzero(D[:, 0] == p.strip)); els = r.permutation(np.flatnonzero(D[:, 0] != p.strip))
        for j in np.concatenate([own[:400], els[:100]]):
            b, dy, dx = map(int, D[j]); c = np.s_[dy // 4:dy // 4 + 32, dx // 4:dx // 4 + 32]
            if S[b].used[c][foot].max() >= 20: continue
            e = (S[b].maps[(slice(None), slice(None)) + c] * q4).sum((2, 3))
            if abs(int(e[0].argmax()) - g) <= 1: t_ = float(apart(e, H)); s_ = (e - H)[0, 10:16]; t_ <= limit and E.append((t_ + float(abs(SUM[1] + s_).mean()), b, dy, dx, t_, s_))
        if any(e[1] == p.strip for e in E): E = [e for e in E if e[1] == p.strip]
        if not E: lost['no_twin'] += 1; shut[k] += 1; continue
        _, b, dy, dx, tfar, s1 = min(E, key=lambda e: e[0])
        if worse(1, s1): lost['balance'] += 1; shut[k] += 1; continue
        dv = S[b].v[:, dy:dy + T, dx:dx + T]; dt = int(prof(dv, f).argmax()); gv, gl = W.cut(i, oy, ox); g = int(prof(gv, f).argmax())
        if abs(g - top) > 1 or abs(dt - g) > 1: shut[k] += 1; continue          # counted again px by px
        j = len(R); X[2 * j], Y[2 * j] = lay(gv, gl, v, a, l); X[2 * j + 1], Y[2 * j + 1] = lay(gv, gl, dv, a, np.zeros((T, T), np.uint8)); Y[2 * j][a < 1] = 255; Y[2 * j + 1][a < 1] = 255; ink = int((inner(Y[2 * j]) == 1).sum()); assert ink > 0 and not (Y[2 * j + 1] == 1).any(); R.append((k, p.strip, y + s.y0, x + s.x0, i, oy, ox, b, dy + S[b].y0, dx + S[b].x0, ink, top, g, dt)); M.append(m); W.mark(gi, oy, ox, under); S[b].used[dy // 4:dy // 4 + 32, dx // 4:dx // 4 + 32][foot] += 1; GAP.append((far, tfar)); SUM += np.stack([s0, s1]); deal[k] += 1; shut[k] = 0
        if len(R) % 100 == 0: print(len(R), f'pairs, {time.time() - t0:.0f} s', lost, 'left apart, ground and twin', np.mean(GAP[-100:], 0).round(1), 'signed, layers 10 to 15', (SUM / len(R)).mean(1).round(2), 'largest', (abs(SUM) / len(R)).max(1).round(2), flush=True)
    X.flush(); Y.flush(); pairs = len(R)
    if 2 * pairs < len(X):
        for f, a in (('v', X), ('b', Y)):
            c = np.lib.format.open_memmap(f'{out}/{f}_.npy', 'w+', np.uint8, (2 * pairs,) + a.shape[1:])
            for i in range(0, 2 * pairs, 100): c[i:i + 100] = a[i:i + 100][:2 * pairs - i]
            c.flush(); os.replace(f'{out}/{f}_.npy', f'{out}/{f}.npy')
        X, Y = (np.load(f'{out}/{f}.npy', mmap_mode='r') for f in 'vb')
    np.save(f'{out}/GAP.npy', np.array(GAP, np.float32)); R = np.array(R, np.int32); np.save(f'{out}/PAIRS.npy', R); np.save(f'{out}/MIDDLES.npy', np.array(M, np.float32)); c = np.bincount(R[:, 0], minlength=len(P)); import resource
    I = dict(name='moved', rule='319 8eb535ecc4cd1b11774e5bc932a06a06', pairs=pairs, count=count, ground_label='unknown', limit=limit, seed=seed, fields=FIELDS, pieces=[dict(no=k, strip=S[p.strip].name, y=int(p.y + p.ink[:, 0].min() + S[p.strip].y0), x=int(p.x + p.ink[:, 1].min() + S[p.strip].x0), h=int(np.ptp(p.ink[:, 0]) + 1), w=int(np.ptp(p.ink[:, 1]) + 1), ink_px=p.n, laid=int(c[k])) for k, p in enumerate(P)], ground_pieces=len({W.src[i].split('|')[0] for i in R[:, 4]}), ground_crops=len(set(R[:, 4].tolist())), left_out=lost, md5={f: md5(f'{out}/{f}') for f in ('v.npy', 'b.npy', 'PAIRS.npy', 'MIDDLES.npy')}, sources=PIN, ground=md5(GR), code=md5(os.path.abspath(__file__)), px=[int((np.asarray(Y[j::2])[:, RIM:-RIM, RIM:-RIM] == q).sum()) for j in (0, 1) for q in (0, 1, 255)]); json.dump(I, open(f'{out}/INFO.json', 'w'), indent=1)
    print(pairs, 'pairs on', I['ground_pieces'], 'pieces of ground;', 'pieces of stroke laid', c.min(), 'to', c.max(), 'times;', 'px bare, ink, unknown: with ink', I['px'][:3], 'twins', I['px'][3:], lost, f'{time.time() - t0:.0f} s, {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30:.2f} GB', I['md5'])
if __name__ == '__main__': make(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4].split(','), sys.argv[5], float(sys.argv[6]))

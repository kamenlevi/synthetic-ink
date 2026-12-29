"""live.py (lab million, 22 Dec 2026; the lead 17:20:39): A LIVE MAKER. Real marks of ink laid whole on other bare papyrus of the same scroll, with a bare twin, at the moment a crop is asked for. Nothing on disk but a small index; every number i gives another crop, the same i always the same bits, so a restart goes on as if nothing had been. OURREADER-M alone, this Mac alone.
FORM (lab scale128 17:27:07): m = open_(entry); m.pair(g) -> v, l, v0, l0 (scan with ink, label, its twin, label; 1 ink, 0 bare, 255 unknown; not turned, no look changed), all chance from the Generator g; m.names() for the record. entry: {'live': 'new213'} or {'live': ['new213', 'p0500_42'], 'parts': [.9, .1]}
HOW (food.py d67ff8cf, food_pack.py and own.py of lab moveteach, written anew for speed): a mark = joined ink of the label b0, 1,000 to 60,000 px, all 17 layers in one piece, right way up, full inside its outline, faded over 6 px, raw grey; 1 to 4 in a crop. Never on a window that is the same piece or shows papyrus nearer than 135 voxels in the scan. The twin: the same ground, the same outlines, filled with bare papyrus, from the mark's own window where there is room. Bare = label 0 AND inside the label scan (0139) AND no layer missing.
NEW: ground and bare patch are CHOSEN to suit the mark below the sheet (mean of layers 11 to 16 over 52 px, million/code/food0139.py's Both), because my pieces came from darker places than their grounds.
VERSION 3 = version 2 (71e78e5d, the checker passed 22 Dec 18:40:00) with SURE LABELS: "sure": "/folder/with/y0.npy and shut.npy" beside "live" in the entry (one pack). The same number gives the same pair, scan, twin and twin's label bit for bit; only the letter's label changes: a laid ink px carries how surely the organisers' net called it ink IN ITS OWN PLACE, the ring round it stays unknown (lab scale128's RIM = 0), coded as lab scale128's food3k.py does (2 to 196, its code() copied line for line from 96ae70aa). Shut px stay unknown; the ground, the twin and every bare px keep today's label; food3k.py's hard() gives version 2's label back. Without "sure" it is version 2.
VERSION 2 (after beccddbd, which the checker passed 22 Dec 18:13:26): (1) ground and patch suit the mark in layers 0 to 3 as well; (2) dealt by what gets LAID (lab moveteach 18:08:02: small marks came 3 times as often as large ones): 'tune' lays crops, counts, and stores two weights a true mark in the index, one for the first mark of a crop and one for the fillers; names() says how many marks were really laid.
  live.py index PACK | tune PACK N ROUNDS | time PACK N | rule PACK N (ink less twin by depth); test_live.py beside it"""
import os, sys, json, time, hashlib; os.environ.setdefault('OMP_NUM_THREADS', '1'); import numpy as np, cv2; cv2.setNumThreads(1)
H = os.path.dirname(os.path.abspath(__file__)); LB = 'LABS/'; R = 'DISK/Prizes/atra9'; T, W, Z, FADE, RIM, MOST, LEAST, MAX = 256, 1024, 17, 6, 8, 4, 1000, 60000
PACKS = {'new213': dict(v='v.npy', scan='SCAN_new213.npz', read=True, faint='58fbf0e5db845d31d470a389850217f6'), 'p0500_42': dict(v='v0.npy', scan='SCAN_p0500_42.npz', read=False, old_only='b0eb77b50f467ff5c3c9db20c4d461d4')}
bits = lambda a: np.packbits(a, axis=-1); full = lambda a, n: np.unpackbits(a, axis=-1, count=n).astype(bool)
def md5(p):
    with open(p, 'rb') as f: return hashlib.file_digest(f, 'md5').hexdigest()
class Scan:
    """reads rows straight from the file: no mapped pages that count as this program's memory"""
    def __init__(s, f): a = np.load(f, mmap_mode='r'); s.shape, s.off = a.shape, a.offset; assert a.dtype == np.uint8 and a.shape[1:] == (Z, W, W) and a.flags['C_CONTIGUOUS']; del a; s.f = os.open(f, os.O_RDONLY)
    def cut(s, w, y, x, h, b): return np.stack([np.frombuffer(os.pread(s.f, h * W, s.off + ((w * Z + k) * W + y) * W), np.uint8).reshape(h, W)[:, x:x + b] for k in range(Z)])
def grey(v): return np.rint(cv2.blur(cv2.resize(v.mean(0, dtype=np.float32), (256, 256), interpolation=cv2.INTER_AREA), (13, 13)))
def index(pack):
    q = PACKS[pack]; D = f'{R}/{pack}'; N = json.load(open(f'{D}/names.json')); S = Scan(f'{D}/{q["v"]}'); n = len(N); names = [a['name'] for a in N]; read = None; k3, k9 = np.ones((3, 3), np.uint8), np.ones((9, 9), np.uint8)
    if q['read']: sys.path.insert(0, f'{LB}/moveteach/code'); import own as OW; read = OW.read_(pack, names)
    bare, hole, bad = (np.zeros((n, W, W // 8), np.uint8) for _ in range(3)); deep, top = (np.zeros((n, 256, 256), np.uint8) for _ in range(2)); M, P = [], []; big = 0
    for i in range(n):
        v, b = S.cut(i, 0, 0, W, W), np.array(np.load(f'{D}/b0.npy', mmap_mode='r')[i]); h = (v == 0).all(0); d = h | (cv2.dilate(cv2.morphologyEx((v == 0).any(0).astype(np.uint8), cv2.MORPH_OPEN, k3), k9) > 0); hole[i], bad[i] = bits(h), bits(d); bare[i] = bits((b == 0) & ~h & (read[names[i]] if read else True)); deep[i], top[i] = grey(v[11:17]), grey(v[0:4])
        m, C, box, _ = cv2.connectedComponentsWithStats((b == 1).astype(np.uint8), connectivity=8); big += int((box[1:, 4] > MAX).sum())
        for c in np.flatnonzero((box[1:, 4] >= LEAST) & (box[1:, 4] <= MAX)) + 1: x, y, e, g, k = map(int, box[c]); K = C[y:y + g, x:x + e] == c; M.append((i, y, x, g, e, k)); P.append(bits(K).ravel())
    sc = f'{LB}/moveteach/out/{q["scan"]}'; sm = f'{LB}/moveteach/out/SAMEWHOLE_{pack}.npy'; os.path.exists(sm) or sys.exit(f'REFUSED: {sm} is missing (food_whole.py same): without it doubles of one mark count as several'); d = np.load(sc); who = np.load(sm); assert list(d['names'].astype(str)) == names and len(who) == len(M), 'tables of another pack or other marks'; allow = np.ones(len(M), bool)
    if q.get('old_only'): om = f'{LB}/moveteach/out/OLDMARK_{pack}.npy'; md5(om) == q['old_only'] or sys.exit('OLDMARK is another file'); o = np.load(om); assert len(o) == len(M); allow = o >= 0          # the checker 22 Dec 18:05:38: of 0500P2 only marks that hold a piece of the pack's first list; the added faint ones aren't shown to be ink
    faint = None
    if q.get('faint'):          # the judge's the test rules, 22 Dec 20:26:18: a whole mark whose middle map value is under 208 is never laid
        fm = f'{LB}/scale128/atra/patches/faint_{pack}.npz'; md5(fm) == q['faint'] or sys.exit('the list of faint marks is another file'); o = np.load(fm); shut = {int(w): np.unpackbits(t, axis=-1).astype(bool) for w, t in zip(o['win'], o['bits'])}; sv = f'DISK/Prizes/atra9/sure/{pack}/y0.npy'; Y = np.load(sv, mmap_mode='r'); b_ = np.load(f'{D}/b0.npy', mmap_mode='r'); part = np.zeros(len(M)); mid = np.zeros(len(M))
        for w in sorted({a[0] for a in M}):
            L = cv2.connectedComponents((np.asarray(b_[w]) == 1).astype(np.uint8), connectivity=8)[1]; yv = np.asarray(Y[w])
            for j in [j for j, a in enumerate(M) if a[0] == w]: a = M[j]; g = np.s_[a[1]:a[1] + a[3], a[2]:a[2] + a[4]]; c = np.bincount(L[g].ravel()); c[0] = 0; k = L[g] == c.argmax(); assert k.sum() == a[5], 'a mark of the index is no joined mark of the label'; part[j] = shut[w][g][k].mean() if w in shut else 0; v = yv[g][k]; v = v[v > 0]; mid[j] = np.median(v) if len(v) else 0
        assert set(np.unique(part)) <= {0., 1.}, 'a mark shut in part'; no = (part > 0) | (mid < 208); print(f'faint: {int((part > 0).sum())} marks by the list, {int((mid < 208).sum())} by my own middle value, {int(((part > 0) != (mid < 208)).sum())} called differently (shut by either)'); allow &= ~no; faint = int(no.sum())
    f = f'{H}/idx_{pack}.npz'; np.savez_compressed(f, near=d['d'] < 135, who=who, allow=allow, bare=bare, hole=hole, bad=bad, deep=deep, top=top, marks=np.array(M, np.int32), at=np.cumsum([0] + [len(p) for p in P]), px=np.concatenate(P), names=np.array(names), seg=np.array([str(a['seg']) for a in N]), src=json.dumps(dict(v=md5(f'{D}/{q["v"]}'), b=md5(f'{D}/b0.npy'), names=md5(f'{D}/names.json'), scan=md5(sc), same=md5(sm)))); print(pack, n, 'windows,', int(allow.sum()), 'allowed of', len(M), f'marks of {LEAST:,} to {MAX:,} px on', len({N[a[0]]['seg'] for a in M}), 'pieces;', big, 'larger ones left out; index', round(os.path.getsize(f) / 1e6, 1), 'MB', md5(f)); import resource; print('peak', round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2), 'GB')
def quarter(k): h, b = k.shape; p = np.zeros((-(-h // 4) * 4, -(-b // 4) * 4), np.float32); p[:h, :b] = k; return cv2.resize(p, (p.shape[1] // 4, p.shape[0] // 4), interpolation=cv2.INTER_AREA)
class Stock:
    now = {}
    def __new__(c, pack): return c.now.get(pack) or c.now.setdefault(pack, super().__new__(c))
    def __init__(s, pack):
        if hasattr(s, 'n'): return
        f = f'{H}/idx_{pack}.npz'; z = np.load(f); s.pack, s.file = pack, f; s.bare, s.hole, s.bad, s.M, s.at, s.px, s.names = (z[k] for k in ('bare', 'hole', 'bad', 'marks', 'at', 'px', 'names')); s.deep = np.stack([z['deep'], z['top']], -1).astype(np.float32); s.S = Scan(f'{R}/{pack}/{PACKS[pack]["v"]}'); s.seg = z['seg']; s.near = z['near'] | (s.seg[:, None] == s.seg); s.n = len(s.names)
        s.low = np.stack([np.rint(cv2.resize((full(b, W) & ~full(q, W)).astype(np.float32), (256, 256), interpolation=cv2.INTER_AREA) * 255) for b, q in zip(s.bare, s.bad)]); s.room = (s.low == 255).mean((1, 2)); s.src = json.loads(str(z['src'])); D = f'{R}/{pack}'; assert md5(f'{D}/b0.npy') == s.src['b'] and md5(f'{D}/names.json') == s.src['names'], 'labels or names changed since the index was made'; assert all(((v := s.S.cut(w, 0, 0, W, W)) == 0).all(0).tobytes() == full(s.hole[w], W).tobytes() and np.array_equal(grey(v[11:17]), z['deep'][w]) and np.array_equal(grey(v[0:4]), z['top'][w]) for w in (0, s.n // 2, s.n - 1)), 'the scan is not the one of the index'
        s.host_ok = [np.flatnonzero(~s.near[w] & (s.room > .05)) for w in range(s.n)]; s.kin = [np.flatnonzero((s.seg == s.seg[w]) & (s.room > .02) & (np.arange(s.n) != w)) for w in range(s.n)]; s.allow = z['allow']; assert not (PACKS[pack].get('old_only') or PACKS[pack].get('faint')) or s.allow.sum() < len(s.M), 'the added or faint marks are not shut out'; s.M_ok = np.array([j for j, m in enumerate(s.M) if s.allow[j] and len(s.host_ok[m[0]])]); s.who = z['who']; u = {}; [u.setdefault(int(s.who[j]), []).append(int(j)) for j in s.M_ok]; s.groups = [u[k] for k in sorted(u)]; s.true = len(s.groups); s.key = np.array(sorted(u)); s.deal(z['tuned'] if 'tuned' in z.files and len(z['tuned'][0]) == s.true else np.ones((2, s.true))); s.laid = z['laid'] if 'laid' in z.files else None          # marks that are one in the scan (food_whole.py): every true mark equally often, in one of its renderings
    def mark(s, j): w, y, x, h, b, k = s.M[j]; return np.unpackbits(s.px[s.at[j]:s.at[j + 1]].reshape(h, -1), axis=-1, count=b).astype(np.uint8)
    def look(s, a, w, y, x, h, b): return full(a[w, y:y + h], W)[:, x:x + b]
    def piece(s, j, g, inside):
        """mark j -> outline, weight and the box it's cut from; inside: small and whole. Else as a 256 px crop at a random place over it sees it"""
        assert s.allow[j], 'a mark that is shut out'; w, y, x, h, b, k = map(int, s.M[j]); p = RIM + 2; K = np.pad(s.mark(j), p); d = cv2.distanceTransform(1 - K, cv2.DIST_L2, 5); y, x, h, b = y - p, x - p, h + 2 * p, b + 2 * p; a0, a1, c0, c1 = max(0, -y), min(h, W - y), max(0, -x), min(b, W - x)
        if not inside:
            ys, xs = np.nonzero(K)
            for _ in range(20):
                q = int(g.integers(len(ys))); oy, ox = (int(np.clip(v - g.integers(0, T), 0, W - T)) for v in (y + ys[q], x + xs[q]))
                if ((ys + y >= oy) & (ys + y < oy + T) & (xs + x >= ox) & (xs + x < ox + T)).sum() >= min(2500, .5 * len(ys)): break
            else: return None
            a0, a1, c0, c1 = max(a0, oy - y), min(a1, oy + T - y), max(c0, ox - x), min(c1, ox + T - x)
        elif max(h, b) > 220 or a0 or c0 or a1 < h or c1 < b: return None
        K, d = K[a0:a1, c0:c1] > 0, d[a0:a1, c0:c1]; y, x = y + a0, x + c0; t = np.interp(d, (0, FADE), (1, 0)).astype(np.float32)
        if (s.look(s.bad, w, y, x, *K.shape) & (t > 0)).any(): return None
        n = d <= RIM; r = dict(j=j, w=w, y=y, x=x, K=K, t=t, near=n, q=quarter(n.astype(np.float32)), deep=s.deep[w][y // 4:(y + K.shape[0]) // 4 + 1, x // 4:(x + K.shape[1]) // 4 + 1].mean((0, 1)))
        if not inside: r['cy'], r['cx'] = y - oy, x - ox
        return r
    def spot(s, low, deep, k, want, g, need=.97, most=6., size=None):
        """a corner (in 4 px blocks) where the outline lies on bare papyrus whose depths are as grey as wanted; by lot among the eight best"""
        if k.shape[0] > low.shape[0] or k.shape[1] > low.shape[1]: return None
        m = cv2.matchTemplate(low, k, cv2.TM_CCORR); c = np.flatnonzero(m.ravel() >= need * 255 * k.sum())
        if not len(c): return None
        c = c[g.integers(0, len(c), 400)] if len(c) > 400 else c; y, x = np.divmod(c, m.shape[1]); d = np.abs(deep[y + k.shape[0] // 2, x + k.shape[1] // 2] - want).max(-1); o = np.argsort(d, kind='stable')[:8]; o = o[d[o] <= max(d[o[0]], most)]; q = o[int(g.integers(len(o)))]; return int(y[q]), int(x[q]), float(d[q])
    def patch(s, p, host, g):
        h, b = p['K'].shape; own = p['w']; kin = s.kin[own]; best = None
        for t in range(24):
            w = own if t < 2 else int(kin[g.integers(len(kin))]) if len(kin) and t < 12 else int(g.integers(s.n))
            if s.near[w, host] or s.room[w] < .02: continue
            c = s.spot(s.low[w], s.deep[w], p['q'], p['deep'], g)
            if c is None: continue
            y, x = min(4 * c[0], W - h), min(4 * c[1], W - b)
            if (s.look(s.bad, w, y, x, h, b) & (p['t'] > 0)).any() or (s.look(s.bare, w, y, x, h, b) & p['K']).sum() < .95 * p['K'].sum(): continue
            if best is None or c[2] < best[3]: best = w, y, x, c[2]
            if best[3] <= 6 or t >= 12: break
        return best
    def deal(s, a): s.weight = a; s.cum = np.cumsum(a, 1) / a.sum(1, keepdims=True)
    def one(s, g, k): v = s.groups[int(np.searchsorted(s.cum[k], g.random(), 'right').clip(0, s.true - 1))]; return int(v[int(g.integers(len(v)))])
    def lay(s, g):
        """one crop: ground, corner, pieces"""
        for _ in range(200):
            j = s.one(g, 0); p = s.piece(j, g, False)
            if p is None: continue
            k = np.zeros((T, T), np.float32); k[p['cy']:p['cy'] + p['K'].shape[0], p['cx']:p['cx'] + p['K'].shape[1]] = p['near']; k = cv2.resize(k, (64, 64), interpolation=cv2.INTER_AREA); cand = s.host_ok[p['w']]; best = None; ok = 0
            mid = (p['cy'] + p['K'].shape[0] // 2) // 4 - 32, (p['cx'] + p['K'].shape[1] // 2) // 4 - 32
            for _ in range(24):
                w = int(cand[g.integers(len(cand))]); c = s.spot(s.low[w], np.roll(s.deep[w], (-mid[0], -mid[1]), (0, 1)), k, p['deep'], g)
                if c is None or s.look(s.hole, w, 4 * c[0], 4 * c[1], T, T).mean() > .1: continue
                ok += 1
                if best is None or c[2] < best[3]: best = w, 4 * c[0], 4 * c[1], c[2]
                if best[3] <= 4 or ok == 6: break
            if best is None: continue
            w, y0, x0, _ = best; laid, taken, low = [], np.zeros((T, T), bool), s.low[w][y0 // 4:y0 // 4 + 64, x0 // 4:x0 // 4 + 64].copy(); dp = s.deep[w][y0 // 4:y0 // 4 + 64, x0 // 4:x0 // 4 + 64]
            def put(p, y, x):
                h, b = p['K'].shape; at = np.s_[y:y + h, x:x + b]
                if y + h > T or x + b > T or (taken[at] & p['near']).any() or (s.look(s.bad, w, y0 + y, x0 + x, h, b) & (p['t'] > 0)).any(): return False
                q = s.patch(p, w, g)
                if q is None: return False
                laid.append((p, y, x, q)); taken[at] |= p['near']; e = np.zeros((T, T), np.float32); e[at] = p['near']; low[cv2.resize(e, (64, 64), interpolation=cv2.INTER_AREA) > 0] = 0; return True
            if not put(p, p['cy'], p['cx']): continue
            for _ in range(int(g.integers(4, 12))):
                if len(laid) == MOST: break
                j = s.one(g, 1)
                if s.near[s.M[j][0], w] or s.who[j] in [s.who[a[0]['j']] for a in laid] or max(s.M[j][3:5]) > 200: continue
                p = s.piece(j, g, True); c = p and s.spot(low, dp, p['q'], p['deep'], g, .98)
                if c: put(p, 4 * c[0], 4 * c[1])
            return w, y0, x0, laid
        raise RuntimeError('no crop can be laid')
    def certain(s, q, l):
        """the letter's label with the source's own certainty in it"""
        w, y0, x0, laid = q; o = l.copy(); hole = s.look(s.hole, w, y0, x0, T, T)
        for p, y, x, _ in laid:
            h, b = p['K'].shape; g = np.s_[y:y + h, x:x + b]; W0, Y0, X0 = p['w'], p['y'], p['x']; a = X0 // 8; sh = np.unpackbits(np.asarray(s.shut[W0][Y0:Y0 + h, a:(X0 + b + 7) // 8]), axis=1)[:, X0 - 8 * a:X0 - 8 * a + b].astype(bool); own = np.where(p['K'], 1, 255); c = code(own, np.asarray(s.value[W0][Y0:Y0 + h, X0:X0 + b]), sh)
            put = p['K'] & ~hole[g] & (o[g] == 1); o[g] = np.where(put, c, o[g])
        return o
    def paint(s, q):
        """-> letter crop, label, twin, label"""
        w, y0, x0, laid = q; G = s.S.cut(w, y0, x0, T, T); hole = s.look(s.hole, w, y0, x0, T, T); L = np.where(s.look(s.bare, w, y0, x0, T, T), 0, 255).astype(np.uint8); V, B, M = G.copy(), G.copy(), L.copy()
        for p, y, x, (pw, py, px, _) in laid:
            h, b = p['K'].shape; g = np.s_[y:y + h, x:x + b]; at = (slice(None), *g); on = (p['t'] > 0) & ~hole[g]
            for X, a in ((V, (p['w'], p['y'], p['x'])), (B, (pw, py, px))): f = G[at].astype(np.float32); X[at] = np.where(on, np.rint(f + p['t'] * (s.S.cut(*a, h, b) - f)).astype(np.uint8), X[at])
            for Y, v in ((L, np.where(p['K'], 1, 255)), (M, np.where(p['K'] & s.look(s.bare, pw, py, px, h, b), 0, 255))): Y[g] = np.where(p['near'], v, Y[g])
        L[hole] = M[hole] = 255; return V, L, B, M
    def make(s, i, seed): return s.paint(s.lay(np.random.default_rng([948000, seed, i])))
def code(l, value, shut):          # food3k.py 96ae70aa, line for line
    t = np.clip(value.astype(np.int16) - LOW, 0, SPAN) // 2; h = np.where(l == 1, 2, np.where(l == 0, 0, 1)); c = (2 + t + N65 * h).astype(np.uint8); c[(h == 0) & (t == 0)] = 0; c[(h == 2) & (t == SPAN // 2)] = 1; c[((h == 1) & (t == 0)) | shut] = 255; return c
LOW, SPAN, N65 = 64, 128, 65
class Live:
    """lab scale128's form (22 Dec 17:27:07): pair(g) -> v, l, v0, l0, everything random from the Generator g alone"""
    def __init__(s, entry):
        e = {'live': entry} if isinstance(entry, str) else entry; p = e['live']; p = [p] if isinstance(p, str) else list(p); s.stocks = [Stock(q) for q in p]; w = [float(v) for v in e.get('parts', [q.true for q in s.stocks])]; assert len(w) == len(p) and min(w) >= 0 < sum(w); s.c = np.cumsum(w) / sum(w); s.sure = e.get('sure')
        if s.sure:
            assert len(s.stocks) == 1, 'sure: one pack'; q = s.stocks[0]; I = json.load(open(f'{s.sure}/INFO.json')); assert I['pack'] == q.pack and I['b0'] == q.src['b'], 'sure: made for another pack or label'; q.value, q.shut = (np.load(f'{s.sure}/{f}.npy', mmap_mode='r') for f in ('y0', 'shut')); assert q.value.shape == (q.n, W, W) and q.shut.shape == (q.n, W, W // 8)
    def pair(s, g):
        q = s.stocks[0] if len(s.stocks) == 1 else s.stocks[int(np.searchsorted(s.c, g.random(), 'right').clip(0, len(s.c) - 1))]
        for _ in range(50):
            z = q.lay(g); v, l, v0, l0 = o = q.paint(z)
            if (l == 1).sum() >= 60 and min((l == 0).sum(), (l0 == 0).sum()) >= 800: return (v, q.certain(z, l), v0, l0) if s.sure else o          # what the trainer asks of its own crops; else the next draw from the same g
        raise RuntimeError('fifty poor crops in a row')
    def names(s): return dict(maker=['million/live3/live.py', md5(os.path.abspath(__file__))], sure=[s.sure, md5(f'{s.sure}/y0.npy'), md5(f'{s.sure}/shut.npy')] if s.sure else None, shares=np.diff(np.r_[0, s.c]).round(4).tolist(), packs={q.pack: dict(windows=q.n, marks=len(q.M_ok), marks_in_the_pack=q.true, marks_laid=int((q.laid > 0).sum()) if q.laid is not None else 'not counted', worth_equal=round(float(q.laid.sum() ** 2 / (q.laid.astype(float) ** 2).sum())) if q.laid is not None else 'not counted', index=md5(q.file), files=q.src) for q in s.stocks})
def open_(entry): return Live(entry)
def tune(pack, n, rounds):
    """lay crops, count how often every true mark comes, first or as a filler, and shift both weights towards even; at most 5 times the middle one"""
    S = Stock(pack); at = {int(k): i for i, k in enumerate(S.key)}; w = np.ones((2, S.true)); t0 = time.time()
    for q in range(rounds + 1):
        S.deal(w); u = np.zeros((2, S.true)); tries = np.zeros(S.true)
        for i in range(n if q < rounds else 2 * n):
            for m, (p, *_) in enumerate(S.lay(np.random.default_rng([950000, q, i]))[3]): u[min(m, 1), at[int(S.who[p['j']])]] += 1
        t = u.sum(0); px = np.array([max(S.M[j][5] for j in v) for v in S.groups]); o = np.argsort(px); print(f'round {q}: laid {int(t.sum())}, different {(t > 0).sum()} of {S.true}, worth {t.sum() ** 2 / (t ** 2).sum():.0f}, most used {t.max():.0f}; by size, fifths:', [round(float(t[v].mean()), 2) for v in np.array_split(o, 5)], f'; {time.time() - t0:.0f} s', flush=True)
        if q < rounds: f = (t.mean() + 1) / (t + 1); w = np.clip(w * f[None] ** .8, None, 5 * np.median(w, 1, keepdims=True)); w /= np.median(w, 1, keepdims=True); w = np.minimum(w, 5)
    z = dict(np.load(S.file)); z.update(tuned=w, laid=t.astype(np.int32)); np.savez_compressed(S.file, **z); print(pack, 'index', md5(S.file))
def main(c, pack, n=0, rounds=0):
    import resource; n = int(n); gb = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9
    if c == 'index': return index(pack)
    if c == 'tune': return tune(pack, n, int(rounds))
    t = time.time(); S = Stock(pack); print(f'{pack}: {S.n} windows, {len(S.M_ok)} marks, open in {time.time() - t:.1f} s, {gb():.2f} GB', flush=True)
    if c == 'time':
        a = []; b = []
        for i in range(n): t, u = time.time(), time.process_time(); S.make(i, 1); a.append(time.time() - t); b.append(time.process_time() - u)
        print(f'{n} crops with twins: clock middle {np.median(a) * 1e3:.0f} ms, 95 % {np.percentile(a, 95) * 1e3:.0f}, longest {max(a) * 1e3:.0f}; core mean {np.mean(b) * 1e3:.0f} ms; peak {gb():.2f} GB')
        import cProfile, pstats; p = cProfile.Profile(); p.enable(); [S.make(i, 2) for i in range(min(n, 40))]; p.disable(); pstats.Stats(p).sort_stats('tottime').print_stats(9)
    if c == 'rule': rule(S, n)
def rule(S, n, seed=3):
    sys.path.insert(0, f'{LB}/million/code'); D = (slice(0, 4), slice(4, 8), slice(8, 11), slice(11, 14), slice(14, 17)); O = []; U = {}; k = []; own = 0; gap = []
    for i in range(n):
        v, y, b, m = S.make(i, seed); q = S.lay(np.random.default_rng([948000, seed, i])); k.append(len(q[3])); own += sum(a[3][0] == a[0]['w'] for a in q[3]); gap += [(a[3][3]) for a in q[3]]; [U.__setitem__(S.who[a[0]['j']], U.get(S.who[a[0]['j']], 0) + 1) for a in q[3]]; e = y == 1; d = cv2.distanceTransform((~e).astype(np.uint8), cv2.DIST_L2, 5); r = (d >= 9) & (d <= 80) & (y == 0) & (m == 0)
        if e.sum() > 300 and r.sum() > 300: f = lambda x: [x[l][:, e].mean() - x[l][:, r].mean() for l in D]; O.append(f(v) + f(b))
    O = np.array(O); g = O[:, :5] - O[:, 5:]; say = lambda t, a: print(f'{t:14s}', ' '.join(f'{x:+.1f}({s:.1f})' for x, s in zip(a.mean(0), 2 * a.std(0) / len(a) ** .5))); print(f'{len(O)} rows of {n}, {np.mean(k):.2f} marks a crop, {len(U)} different, most used {max(U.values())}; patches from the own window {own / sum(k):.2f}; patch depth off by {np.mean(gap):.1f} grey; grey by layers 0-3 4-7 8-10 11-13 14-16 (2 errors)'); say('ink less beside', O[:, :5]); say('twin less beside', O[:, 5:]); say('ink less twin', g)
if __name__ == '__main__': main(*sys.argv[1:])

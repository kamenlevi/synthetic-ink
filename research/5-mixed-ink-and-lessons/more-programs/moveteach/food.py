"""food.py (lab moveteach, for Atra v9, coord/READERWORK9.md): whole REAL letters moved to new spots, each crop with its BARE TWIN. This Mac only.
A crop = 17 x 256 x 256 px of raw papyrus of Paris 4, half P4A, with 1 to 4 real letters laid into its bare parts: all 17 layers in one piece, right way up, full inside the outline, faded out over 6 px, IN ITS OWN RAW GREY, no scaling (lab million 13:43:54: air and papyrus are equally bright in all windows; scaling by middle and spread shifts the air). Its twin = the same papyrus with BARE papyrus of a third place laid into the same outlines the same way: it differs inside outline + 6 px only.
Labels: letter crop 1 inside the outlines, twin 0 there; 255 for 8 px round them; the new papyrus itself 0 where the public label is surely bare, 255 where it isn't (its own writing teaches nothing here); 255 on holes.
Letters come from a deck: every letter once before any comes again. Letters: every clear mark of the 180 training windows of half P4A (lab million's rule in bank.py: public mark >= 128, its middle >= 208; 1,380 marks), new papyrus and bare patches from the same 180 (the judge 22 Dec 13:40:44, for v9 and its children alone, never v10 or v12); a letter never on its own place, a patch never on its own place.
Form of scale128/atra/v9.py 'ready': v.npy b.npy pair.npy v_bare.npy b_bare.npy, plus LETTERS.npz (what lies where) and INFO.json; {"dir": .., "name": "moved", "ink": true, "soft": true} and the same with "ink": false.
"""
import os, sys, json, time, hashlib, shutil
os.environ.setdefault('OMP_NUM_THREADS', '1'); LB = 'LABS/'; sys.path.insert(0, f'{LB}/loop0211/code'); sys.path.insert(0, f'{LB}/moveteach/code')
import numpy as np, cv2, own4 as O; cv2.setNumThreads(1)
T, W, FADE, RIM, MOST = 256, 1024, 6, 8, 4; KIT = O.KIT; ALLOW = f'{LB}/million/out/ALL180.txt'; PIN = '53d8f4c586c953155c2690eb376644c4'; FLOOR = 90
md5f = lambda p: hashlib.file_digest(open(p, 'rb'), 'md5').hexdigest(); md5f(ALLOW) == PIN or sys.exit('REFUSED: the list of windows changed'); WIN = sorted(open(ALLOW).read().split())
free = lambda d: shutil.disk_usage(d).free / 1e9
paste = lambda host, src, w: np.rint(host + w * (src.astype(np.float32) - host)).astype(np.uint8)          # raw grey on raw grey


class Stock:
    """the windows: scan (read from the disk), sure bare px, holes, clear marks"""
    def __init__(s):
        st = json.load(open(f'{KIT}/STORES.json'))['stores']; assert set(st) == set(WIN); man = {q['win']: q for q in json.load(open(f'{KIT}/MANIFEST_V5.json'))['windows']}; R = {k: O.rows(f'{KIT}/{k}_0.npy') for k in ('pap', 't', 'sv')}; s.V = np.load(f'{KIT}/sv_0.npy', mmap_mode='r'); allow = O.bare_rule(); s.place = {w: str(man[w]['comp']) for w in WIN}; assert all(s.place.values()); s.bare, s.low, s.row, s.hole, s.C, s.L = {}, {}, {}, {}, {}, {}
        for w in WIN:
            i = st[w][1]; P, t = np.unpackbits(R['pap'](i), axis=-1).astype(bool), R['t'](i); s.row[w] = i; s.hole[w] = (R['sv'](i) == 0).all(0); s.bare[w] = allow(t, P) & ~s.hole[w]; s.low[w] = cv2.resize(s.bare[w].astype(np.float32), (256, 256), interpolation=cv2.INTER_AREA); n, C, box, _ = cv2.connectedComponentsWithStats(((t >= 128) & P).astype(np.uint8), connectivity=8); s.C[w] = np.zeros((W, W), np.uint8); m = 0
            for c in range(1, n):
                x, y, b, h, k = box[c]; q = np.s_[y:y + h, x:x + b]; K = C[q] == c
                if k < 120 or np.median(t[q][K]) < 208: continue
                m += 1; assert m < 256; s.C[w][q][K] = m; s.L[len(s.L)] = dict(c=m, box=(int(y), int(x), int(h), int(b)), px=int(k), win=w, whole=max(h, b) <= 200 and min(y, x, W - y - h, W - x - b) > RIM)

    def cut(s, w, y, x, h, b):
        s.n = getattr(s, 'n', 0) + 1
        if s.n % 100 == 0: s.V = np.load(f'{KIT}/sv_0.npy', mmap_mode='r')          # lets go of the pages read so far
        return np.array(s.V[s.row[w], :, y:y + h, x:x + b])

    def look(s, k, y0, x0, h, b):
        """letter k in the box at (y0, x0) of its window -> outline and distance from it (the letter's px outside the box count)"""
        l = s.L[k]; p = RIM + 2; a, c = max(y0 - p, 0), max(x0 - p, 0); K = s.C[l['win']][a:y0 + h + p, c:x0 + b + p] == l['c']; far = cv2.distanceTransform((~K).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE); q = np.s_[y0 - a:y0 - a + h, x0 - c:x0 - c + b]; return K[q], far[q]

    def made(s, k, sy, sx, h, b, y, x):
        K, far = s.look(k, sy, sx, h, b)
        return None if s.hole[s.L[k]['win']][sy:sy + h, sx:sx + b][far < FADE].any() else dict(k=k, K=K, w=np.interp(far, (0, FADE), (1, 0)).astype(np.float32), near=far <= RIM, y=y, x=x, sy=sy, sx=sx)

    def piece(s, k, r):
        """letter k as a crop of 256 px at a random place over it sees it; None if a hole lies in it. Where the letter is cut, the cut lies on the crop's edge"""
        l = s.L[k]; oy, ox, h, b = l['box']; ys, xs = np.nonzero(s.C[l['win']][oy:oy + h, ox:ox + b] == l['c']); p = RIM + 1
        for _ in range(20):
            j = int(r.integers(len(ys))); y0, x0 = (int(np.clip(v - r.integers(0, T), 0, W - T)) for v in (oy + ys[j], ox + xs[j]))
            if ((ys + oy >= y0) & (ys + oy < y0 + T) & (xs + ox >= x0) & (xs + ox < x0 + T)).sum() >= min(2500, .5 * len(ys)): break
        else: return None
        a, e, c, d = max(y0, oy - p), min(y0 + T, oy + h + p), max(x0, ox - p), min(x0 + T, ox + b + p); return s.made(k, a, c, e - a, d - c, a - y0, c - x0)

    def small(s, k): oy, ox, h, b = s.L[k]['box']; p = RIM; return s.made(k, oy - p, ox - p, h + 2 * p, b + 2 * p, 0, 0)


def quarter(near, y, x, H, B):
    """how much of each 4 x 4 px block is under the outline, for an outline whose corner lies at (y, x)"""
    k = np.zeros((4 * H, 4 * B), np.float32); k[y:y + near.shape[0], x:x + near.shape[1]] = near; return cv2.resize(k, (B, H), interpolation=cv2.INTER_AREA)


def fits(low, k, need, r):
    """a random corner (blocks) where at least 'need' of outline k lies on what is open, or None"""
    if k.shape[0] > low.shape[0] or k.shape[1] > low.shape[1]: return None
    m = np.flatnonzero(cv2.matchTemplate(low, k, cv2.TM_CCORR).ravel() >= need * k.sum())
    return divmod(int(m[int(r.integers(len(m)))]), low.shape[1] - k.shape[1] + 1) if len(m) else None


def plan(S, shard, n):
    """-> crops: window, corner, [(piece, y, x in the crop, patch window, its corner)]"""
    r = np.random.default_rng([897000, shard]); ids = sorted(S.L); deck, out, use = [], [], np.zeros(max(ids) + 1, int); P = S.place; miss = {}
    def patch(p, host):
        h, b = p['K'].shape; k = quarter(p['near'], 0, 0, -(-h // 4), -(-b // 4))
        for _ in range(80):
            w = WIN[int(r.integers(len(WIN)))]; c = fits(S.low[w], k, .97, r) if P[w] != P[host] else None
            if c is None: continue
            y, x = min(4 * c[0], W - h), min(4 * c[1], W - b)
            if not (S.hole[w][y:y + h, x:x + b] & (p['w'] > 0)).any() and (S.bare[w][y:y + h, x:x + b] & p['K']).sum() >= .95 * p['K'].sum(): return w, y, x
        return None
    def lay(p, y, x, w, laid, full, low):
        h, b = p['K'].shape
        if (full[y:y + h, x:x + b] & p['near']).any() or not (q := patch(p, w)): return False
        laid.append((p, y, x, *q)); full[y:y + h, x:x + b] |= p['near']; low[quarter(p['near'], y, x, T // 4, T // 4) > 0] = 0; use[p['k']] += 1; return True
    while len(out) < n:
        if len(deck) < 120: deck += r.permutation(ids).tolist()
        k = deck.pop(0); ok = False
        for _ in range(8):
            p = S.piece(k, r)
            if p is None: continue
            t = quarter(p['near'], p['y'], p['x'], T // 4, T // 4)
            for _ in range(25):
                w = WIN[int(r.integers(len(WIN)))]; c = fits(S.low[w], t, .97, r) if P[w] != P[S.L[k]['win']] else None
                if c is None: continue
                y0, x0 = 4 * c[0], 4 * c[1]
                if S.hole[w][y0:y0 + T, x0:x0 + T].mean() > .1: continue
                laid, full, low = [], np.zeros((T, T), bool), S.low[w][c[0]:c[0] + T // 4, c[1]:c[1] + T // 4].copy(); ok = lay(p, p['y'], p['x'], w, laid, full, low); break
            if ok: break
        if not ok: miss[k] = miss.get(k, 0) + 1; continue
        for j in range(min(100, len(deck))):          # whole small letters into what is still bare, in the deck's order
            if len(laid) == MOST: break
            q = deck[j]
            if not S.L[q]['whole'] or q in [v[0]['k'] for v in laid] or P[w] == P[S.L[q]['win']] or (p := S.small(q)) is None: continue
            h, b = p['K'].shape; c = fits(low, quarter(p['near'], 0, 0, -(-h // 4), -(-b // 4)), .98, r)
            if c and 4 * c[0] + h <= T and 4 * c[1] + b <= T and lay(p, 4 * c[0], 4 * c[1], w, laid, full, low): deck[j] = None
        deck = [q for q in deck if q is not None]; out.append((w, y0, x0, laid))
    S.miss = miss; return out, use


def paint(S, q):
    """-> letter crop, its labels, twin, its labels"""
    w, y0, x0, laid = q; H = S.cut(w, y0, x0, T, T); hole = S.hole[w][y0:y0 + T, x0:x0 + T]; L = np.where(S.bare[w][y0:y0 + T, x0:x0 + T], 0, 255).astype(np.uint8); V, B, M = H.copy(), H.copy(), L.copy()
    for p, y, x, pw, py, px in laid:
        h, b = p['K'].shape; g = np.s_[y:y + h, x:x + b]; at = (slice(None), *g); on = (p['w'] > 0) & ~hole[g]; d = S.L[p['k']]['win']
        for X, a in ((V, (d, p['sy'], p['sx'])), (B, (pw, py, px))): X[at] = np.where(on, paste(H[at], S.cut(*a, h, b), p['w']), X[at])
        for Y, v in ((L, np.where(p['K'], 1, 255)), (M, np.where(p['K'] & S.bare[pw][py:py + h, px:px + b], 0, 255))): Y[g] = np.where(p['near'], v, Y[g])
    L[hole] = M[hole] = 255; return V, L, B, M


def make(shard, n, d):
    t0 = time.time(); S = Stock(); Q, use = plan(S, shard, n); t1 = time.time(); z = [v for q in Q for v in q[3]]; u = use[use > 0]; print(f'{len(S.L)} letters of {len(set(l["win"] for l in S.L.values()))} windows, {len(S.miss)} found no spot at times ({sum(S.miss.values())} tries given up), never laid {len(S.L) - len(u)}; planned {n} crops with {len(z)} letters in {t1 - t0:.0f} s', flush=True)
    free('DISK/') - n * 2.3e-3 > FLOOR or sys.exit(f'REFUSED: T9 would fall below {FLOOR} GB'); tmp = d.rstrip('/') + '.part'; os.path.exists(d) and sys.exit('REFUSED: it is there already'); os.makedirs(tmp, exist_ok=True); F = {k: np.lib.format.open_memmap(f'{tmp}/{k}.npy', 'w+', np.uint8, (n, *((17,) if k[0] == 'v' else ()), T, T)) for k in ('v', 'b', 'v_bare', 'b_bare')}
    for i, q in enumerate(Q): F['v'][i], F['b'][i], F['v_bare'][i], F['b_bare'][i] = paint(S, q)
    ink, bare = int((F['b'] == 1).sum()), int((F['b_bare'] == 0).sum()); [f.flush() for f in F.values()]; del F; np.save(f'{tmp}/pair.npy', np.arange(n, dtype=np.int32)); names = np.array(WIN); ix = {w: i for i, w in enumerate(WIN)}
    np.savez_compressed(f'{tmp}/LETTERS.npz', windows=names, crop=np.array([(ix[w], y, x) for w, y, x, _ in Q], np.int32), laid=np.array([(i, p['k'], ix[S.L[p['k']]['win']], y, x, ix[pw], py, px, p['sy'], p['sx'], *p['K'].shape) for i, q in enumerate(Q) for p, y, x, pw, py, px in q[3]], np.int32))
    info = dict(name='moved', what='real letters of Paris 4 half P4A moved whole to new spots; twin: bare papyrus in the same outlines', by='lab moveteach', code=md5f(__file__), windows_list=PIN, shard=shard, crops=n, letters_laid=len(z), different_letters=int(len(u)), worth_equal_letters=round(float(u.astype(float).sum() ** 2 / (u.astype(float) ** 2).sum()), 1), most_used=int(u.max()), least_used=int(u.min()), ink_px=ink, bare_px_twin=bare, donors=sorted({S.L[v[0]['k']]['win'] for v in z}), grounds=sorted({q[0] for q in Q}), patches=sorted({v[3] for v in z}), raw_grey=True, soft=True, md5={k: md5f(f'{tmp}/{k}.npy') for k in ('v', 'b', 'v_bare', 'b_bare', 'pair')}, stays_on_this_Mac=True)
    json.dump(info, open(f'{tmp}/INFO.json', 'w'), indent=1); os.rename(tmp, d); import resource; print(f'{d}: {n} crops, {len(z)} letters ({len(u)} different, worth {info["worth_equal_letters"]}, used {u.min()} to {u.max()} times), {ink / 1e6:.1f} million ink px, painted in {time.time() - t1:.0f} s, peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9:.1f} GB, T9 free {free("DISK/"):.0f} GB', flush=True)


def test(d):
    """from the files alone, against the kit's own scans and labels"""
    bad = []; say = lambda n, ok, more='': (print(('PASS ' if ok else 'FAIL ') + n, more, flush=True), ok or bad.append(n)); I = json.load(open(f'{d}/INFO.json')); F = {k: np.load(f'{d}/{k}.npy', mmap_mode='r') for k in ('v', 'b', 'v_bare', 'b_bare')}; Z = np.load(f'{d}/LETTERS.npz'); WN = Z['windows'].astype(str); C, Q = Z['crop'], Z['laid']; S = Stock(); pl = lambda i: S.place[WN[i]]
    used = set(WN[C[:, 0]]) | set(WN[Q[:, 2]]) | set(WN[Q[:, 5]]); say('files are what INFO.json says', all(md5f(f'{d}/{k}.npy') == v for k, v in I['md5'].items())); say('only the 180 training windows of half P4A', used <= set(WIN), f'{len(used)} windows')
    say('no letter on its own place, no bare patch on its own place', all(pl(C[q[0]][0]) not in (pl(q[2]), pl(q[5])) for q in Q), f'{len(Q)} letters')
    A = []; g = np.random.default_rng(1)
    for i in g.permutation(len(C))[:min(len(C), 300)]:
        w, y0, x0 = WN[C[i][0]], *C[i][1:]; H = S.cut(w, y0, x0, T, T); v, b, t, m = (np.array(F[k][i]) for k in ('v', 'b', 'v_bare', 'b_bare')); near = np.zeros((T, T), bool); K = near.copy(); on = near.copy(); same = []; twice = wrong = 0; cutok = True
        for _, k, dw, y, x, pw, py, px, sy, sx, h, e in Q[Q[:, 0] == i]:
            l = S.L[int(k)]; KK, far = S.look(int(k), sy, sx, h, e); s = (slice(y, y + h), slice(x, x + e)); twice += int((near[s] & (far <= RIM)).sum()); near[s] |= far <= RIM; K[s] |= KK; on[s] |= far < FADE; ok = KK & ~S.hole[w][y0:y0 + T, x0:x0 + T][s]
            edge = np.zeros((T, T), bool); edge[1:-1, 1:-1] = True; f = np.zeros((T, T), bool); f[s] = KK; full = l['px'] == KK.sum(); wrong += WN[dw] != l['win']; cutok = cutok and (full or (f & ~edge).any())
            for X, a, cy, cx in ((v, WN[dw], sy, sx), (t, WN[pw], py, px)): same.append(int((X[(slice(None),) + s] != S.cut(a, cy, cx, h, e))[:, ok].sum()))
        hole = (H == 0).all(0); A.append(((v == H)[:, ~on].all() and (t == H)[:, ~on].all(), (b[~near] == m[~near]).all(), not (m == 1).any(), ((b == 1) == (K & ~hole)).all(), sum(same) == 0 and not wrong, twice == 0, ((v == 0).all(0) == hole).all() and ((t == 0).all(0) == hole).all() and (b[hole] == 255).all() and (m[hole] == 255).all(), (v != t)[:, K].mean() > .5, cutok))
    for n, ok in zip(('letter crop and twin are the untouched papyrus outside outline + 6 px', 'labels of both are the same outside outline + 8 px', 'a twin has no ink label', 'ink label = the outlines, nothing else', "inside the outline lies the letter's own scan (in the twin the bare patch's), px for px", 'no two letters touch', 'holes stay holes and teach nothing', 'letter and twin differ inside the outline', 'a cut letter is cut by the crop itself, never inside it'), np.array(A).all(0)): say(n, bool(ok), f'{len(A)} crops')
    b, m = np.array(F['b'][:]), np.array(F['b_bare'][:]); say('every letter crop has 60 ink px and 800 bare px (what the trainer asks of its own crops)', bool(((b == 1).sum((1, 2)) >= 60).all() and ((b == 0).sum((1, 2)) >= 800).all()), f'least {(b == 1).sum((1, 2)).min()} and {(b == 0).sum((1, 2)).min()}'); sys.path.insert(0, f'{LB}/scale128/atra'); print('teaches ink / bare / nothing in letter crops', np.round([(b == 1).mean(), (b == 0).mean(), (b == 255).mean()], 3), 'twins', np.round([(m == 1).mean(), (m == 0).mean(), (m == 255).mean()], 3))
    print('ALL PASS' if not bad else f'FAILED: {bad}'); sys.exit(1 if bad else 0)


if __name__ == '__main__': make(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]) if sys.argv[1] == 'make' else test(sys.argv[2])

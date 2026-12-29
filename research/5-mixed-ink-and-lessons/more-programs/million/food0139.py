"""lab million food0139.py: food256.py's maker on windows of 0139 in the trainer's own form (scale128/atra/v9.py: v0.npy scan with closed px 0, b0.npy labels already moved onto the ink, m0.npz letters by strength). 0139's ink on 0139's papyrus only. THIS MAC ONLY.
What differs from food256.py: a place = a whole PIECE, so ink never lands on the piece it came from; only letters of middle and strong ink give ink (class 1 and 2); no piece holds a blank px; pieces are larger: of 24 middles the one with most still uncovered is taken, and a piece must fill at least 45 % of what it could while the work is young.
  food0139.py make DIR LIST ROWS SEED OUT     DIR holds v0, b0, m0, names; LIST = names that may be used, one a line
  food0139.py check DIR LIST OUT
PATCHES (after the checker 22 Dec 15:06:16): joined ink over 60,000 px is no letter on 0139. PATCHES=file of scale128/atra/patches: its px give no ink, no outline, no ground called bare, and their letters leave the list; the bank stops if any joined ink over 60,000 px is left."""
import os, sys, json, time; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import food256 as F, numpy as np, cv2; M, N, W, E, D, RIM, CAP = F.M, F.N, F.W, F.E, F.D, F.RIM, F.CAP; md5 = F.md5
SCROLL = os.environ.get('SCROLL', 'PHerc0139'); assert SCROLL in ('PHerc0139', 'PHerc0500P2')          # one scroll a pack; 0500P2 since 22 Dec 15:00 (the judge 14:34:55, the checker 14:52:06)


scan = lambda d: f'{d}/v0.npy' if os.path.exists(f'{d}/v0.npy') else f'{d}/v.npy'


def source(d, lst):
    J = json.load(open(f'{d}/names.json')); L = open(lst).read().split(); nm = [str(q['name']) for q in J]; assert len(set(L)) == len(L) and set(L) <= set(nm), 'a name that isn\'t in the folder'; assert all(q['sample'] == SCROLL for q in J if str(q['name']) in L), f'not {SCROLL}'; r = [nm.index(w) for w in sorted(L)]; return [nm[i] for i in r], np.array(r), [str(J[i]['seg']) for i in r]


def joined(k): return int(cv2.connectedComponentsWithStats(k.astype(np.uint8), connectivity=8)[2][1:, 4].max(initial=0))


def read(r):
    """px of window r where 0139's public label scan was really made (lab real3 22 Dec 15:51:11), 2 cells of 16 px off at its edge; elsewhere a 0 in the label means 'nobody looked', not bare"""
    z = read.z = getattr(read, 'z', None) or np.load(os.environ['LABELSCAN']); c = np.unpackbits(z[f"{os.environ.get('SCANKEY', 'new213')}_{r}"], axis=-1)[:64, :64]; c = cv2.erode(np.pad(c, 2, mode='edge'), np.ones((5, 5), np.uint8), borderType=cv2.BORDER_REPLICATE)[2:-2, 2:-2]; return np.kron(c, np.ones((16, 16), np.uint8)).astype(bool)


class Bank:
    def fresh(s): s.V = np.load(s.file, mmap_mode='r'); s.base = F.ptr(s.V)          # a new mapping: the old one's pages go

    def __init__(s, d, lst):
        s.names, s.row, s.seg = source(d, lst); s.n = len(s.row); s.file = scan(d); s.fresh(); b = np.load(f'{d}/b0.npy', mmap_mode='r'); m = np.load(f'{d}/m0.npz'); assert s.V.dtype == np.uint8 and s.V.shape[1:] == (17, W, W) and s.V.flags['C_CONTIGUOUS']; s.q = np.tile(np.float32([105, 1]), (s.n, 1)); _, s.pl = np.unique(s.seg, return_inverse=True); inv = {int(r): i for i, r in enumerate(s.row)}; ink = np.zeros((s.n, W * W), bool); s.letters = 0; pz = np.load(os.environ['PATCHES']); s.patch = {int(w): np.unpackbits(q, axis=-1).astype(bool) for w, q in zip(pz['win'], pz['bits'])}
        for c in (1, 2):
            for j, (w, a, z) in enumerate(zip(m[f'w0_{c}'], m[f'e0_{c}'][:-1], m[f'e0_{c}'][1:])):
                if int(w) in inv and j not in pz[f'drop{c}']: ink[inv[int(w)], m[f'q0_{c}'][a:z]] = True; s.letters += 1
        ink = ink.reshape(s.n, W, W); s.sd = np.empty((s.n, W, W), np.int8); s.y = np.empty((s.n, W, W), np.uint8); s.bad = np.zeros((s.n, W, W), bool); s.low = np.zeros((s.n, 256, 256), np.uint8); s.sd4 = np.zeros((s.n, 256, 256), np.int8); s.spot = np.zeros((s.n, 193, 193), bool); s.shapes = []; s.deep = np.zeros((s.n, 256, 256), np.float32)
        box = lambda v: (lambda c: c[64:, 64:] - c[:-64, 64:] - c[64:, :-64] + c[:-64, :-64])(np.pad(v.reshape(256, 4, 256, 4).sum((1, 3)).astype(np.int64).cumsum(0).cumsum(1), ((1, 0), (1, 0))))
        for i, r in enumerate(s.row):
            if i % 10 == 0: s.fresh()
            v_ = np.asarray(s.V[r]); s.bad[i] = (v_ == 0).any(0); s.deep[i] = cv2.blur(cv2.resize(v_[11:17].mean(0, dtype=np.float32), (256, 256), interpolation=cv2.INTER_AREA), (13, 13)); y = np.array(b[r]); y = np.where(s.patch[int(r)], np.uint8(255), y) if int(r) in s.patch else y; y = np.where(read(int(r)) | (y == 1), y, np.uint8(255)); s.y[i] = y; assert joined(y == 1) <= 60000, 'a run-together patch is left'; k = ink[i] & (y == 1) & ~s.bad[i]; bare = (y == 0) & ~s.bad[i]; anyink = (y == 1) | (y == 255) & ~s.bad[i]
            s.sd[i] = (np.clip(M.signed(k), -CAP, RIM) * 8).round(); s.sd4[i] = s.sd[i][2::4, 2::4]; away = cv2.distanceTransform((y != 1).astype(np.uint8), cv2.DIST_L2, 5) >= 8; s.low[i] = np.rint(cv2.resize((bare & away).astype(np.float32), (256, 256), interpolation=cv2.INTER_AREA) * 255)
            s.spot[i] = (box(np.asarray(b[r]) == 1) == 0) & (box(bare) >= N * N // 2) & (box(s.bad[i]) == 0)
            n, l, st, _ = cv2.connectedComponentsWithStats(k.astype(np.uint8), connectivity=8)
            for j in range(1, n):
                x, yy, a, h, m_ = st[j]
                if x < 2 or yy < 2 or x + a > W - 2 or yy + h > W - 2 or max(a, h) > 230 or m_ < 1200: continue
                s.shapes.append((M.signed(np.pad(l[yy:yy + h, x:x + a] == j, 12)).clip(-60, 60).astype(np.float32), i))
        s.ink = M.Ink(s.sd); s.at2 = np.argwhere(s.spot); s.fresh()


class Plan(F.Plan):
    LEAST = 1200


class Suited(Plan):
    """after lab inkspec 22 Dec 16:39:11 (made ink too dark below the sheet): raw grey stays, but a piece is CHOSEN to suit the ground where it goes, by the mean of layers 11 to 16 over 52 px; the ink's to the letter's ground, the bare one's to the twin's ground.
    DOESN'T WORK, don't use (logs/below_live.log, 17:03): it mends the twins and not the ink, so ink and twin lie farther apart than before; off unless SUIT=1"""
    def want(s, h, y, x): return float(s.B.deep[h[0], min(max((h[1] + y) // 4, 0), 255), min(max((h[2] + x) // 4, 0), 255)])

    def suit(s, c, w, yx, h, y, x):
        d = np.abs(s.B.deep[w, yx >> 8, yx & 255] - s.want(h, y, x)); k = max(300, int((d <= 4).sum()))
        if k >= len(d): return c, w, yx
        k = np.sort(np.argpartition(d, k)[:k]); return c[k], w[k], yx[k]

    def calm(s, W2, h, y, x, g):
        t = s.want(h, y, x); o = []
        for v in W2[:4]: q = s.bare[v][g.integers(0, len(s.bare[v]), 40)]; d = np.abs(s.B.deep[v, q >> 8, q & 255] - t); o += [(float(a), int(v), int(b)) for a, b in zip(d, q)]
        _, v, q = sorted(o)[int(g.integers(5))]; return v, q >> 8, q & 255


class Both(Suited):
    """Suited, and the GROUND suits the ink too: every ink px must be used equally often, so ink over dark depths needs ground with dark depths. A target is drawn from the ink itself; of up to 20 valid spots the nearest in depth is taken, for letter and twin the same target"""
    def host(s, g, R, no):
        B = s.B
        if no == -1: c = int(s.pool[int(g.integers(len(s.pool)))]); s.goal = float(B.deep[c >> 16, (c & 65535) >> 8, c & 255])
        o = []; need = .97 * R.sum()
        for _ in range(3000):
            w, y, x = map(int, B.at2[int(g.integers(len(B.at2)))])
            if B.pl[w] == no: continue
            d = abs(float(B.deep[w, y + 32, x + 32]) - s.goal)
            if len(o) >= 8 and d > min(o)[0] + 3: continue
            if ((B.y[w, 4 * y:4 * y + N, 4 * x:4 * x + N] == 0) & R).sum() < need: continue
            o.append((d + .02 * int(s.host_use[w, y:y + 64, x:x + 64].mean()), w, y, x))
            if len(o) == 20: break
        if not o: return None
        _, w, y, x = min(o); s.host_use[w, y:y + 64, x:x + 64] += 1; return w, 4 * y, 4 * x


def make(d, lst, rows, seed, dst):
    F.EXT_YES = os.environ['ALLOWED_BY']; names, _, seg = source(d, lst); F.windows = lambda f: (names, 0); F.Bank = lambda n: Bank(d, lst); F.Plan = Suited if os.environ.get('SUIT') == '1' else Plan; F.LARGE = True; F.WHAT = f'pieces of real {SCROLL} ink on {SCROLL} papyrus; raw grey as in the scan; THIS MAC ONLY'; F.SOFT = False; F.make(lst, rows, seed, dst)


def laid(d, lst, dst):
    """own count from recipes and labels, without the patch file: ink px of joined ink over 60,000 px that lie under any ink piece's own box part"""
    names, row, _ = source(d, lst); at = dict(zip(names, row)); R = json.load(open(f'{dst}/RECIPES.json')); b = np.load(f'{d}/b0.npy', mmap_mode='r'); big = {}; near = pieces = 0
    for r in R:
        for p in r['pieces']:
            w = at[p[0]]; pieces += 1
            if w not in big: n, l, st, _ = cv2.connectedComponentsWithStats((np.asarray(b[w]) == 1).astype(np.uint8), connectivity=8); big[w] = np.isin(l, [i for i in range(1, n) if st[i, 4] > 60000])
            near += bool(big[w][p[1], p[2]])
    return pieces, near, sum(v.any() for v in big.values())


def check(d, lst, dst):
    """from the files alone"""
    ok = []; tell = lambda m, c: (ok.append(bool(c)), print('PASS' if c else 'FAIL', m, flush=True)); I = json.load(open(f'{dst}/INFO.json')); R = json.load(open(f'{dst}/RECIPES.json')); tell('md5 of all files', all(md5(f'{dst}/{f}') == k for f, k in (*I['md5'].items(), ('RECIPES.json', I['recipes_md5'])))); names, row, seg = source(d, lst); pl, at = dict(zip(names, seg)), dict(zip(names, row)); use = {w for r in R for w in [g[0] for g in r['ground']] + [p[0] for p in r['pieces']] + [p[4] for p in r['pieces']]}; tell(f'{len(use)} windows on {len({pl[w] for w in use})} pieces, all in the list', use <= set(names)); tell('letter and twin on two different pieces of papyrus, nothing from either ground\'s piece', all(pl[r['ground'][0][0]] != pl[r['ground'][1][0]] and not {pl[g[0]] for g in r['ground']} & {pl[p[k]] for p in r['pieces'] for k in (0, 4)} for r in R))
    n_, k_, w_ = laid(d, lst, dst); tell(f'{n_} pieces, {k_} with their middle on joined ink over 60,000 px ({w_} windows with such ink are used elsewhere)', k_ == 0)
    XX, YY = ([np.load(f'{dst}/{k}{e}.npy', mmap_mode='r') for e in ('', '_bare')] for k in 'vb'); V, B = np.load(scan(d), mmap_mode='r'), np.load(f'{d}/b0.npy', mmap_mode='r'); g = np.random.default_rng(1); a = b = c = e = o_ = 0; sh = []
    for i in sorted(g.choice(len(R), min(150, len(R)), replace=False)):
        r = R[i]; F.drop(*XX, *YY, V, B); y1, y2 = (np.array(v[i]) for v in YY); far = M.dist(y1 != 1) > RIM + 4
        for j, (n, u, v) in enumerate(r['ground']): x = np.array(XX[j][i]); q = np.array(V[at[n], :, u:u + N, v:v + N]); l = np.array(B[at[n], u:u + N, v:v + N]); ch = (x != q).any(0); b += int((l == 1).any()); o_ += int((~read(at[n])[u:u + N, v:v + N] & ((y1, y2)[j] == 0) & (M.dist(y1 != 1) > RIM + 2)).sum()); e += int((x == 0).all(0).any()); a += int((ch & far & (y1 == 0)).sum()) if j == 0 else 0
        c += int((y1 == 1).sum() < 300 or (y2 == 1).any()); sh.append((y1 == 1).mean())
    pc = [p for r in R for p in r['pieces']]; pc = [pc[i] for i in g.choice(len(pc), min(2000, len(pc)), replace=False)]; q_ = sum(int(not read(at[p[4]])[p[5] - E:p[5] + E + 1, p[6] - E:p[6] + E + 1][M.DISK].all()) for p in pc); tell(f'called bare outside the label scan: {o_} px on the grounds, {q_} of {len(pc)} bare pieces', o_ == q_ == 0)
    tell(f'ground unchanged wherever a letter row says bare ({a} px), no real ink on any ground ({b}), no blank px ({e}), 300 ink px in each letter row and none in a twin ({c})', a == b == c == e == 0); P = [len(r['pieces']) / len(r['parts']) for r in R]; print(f'ink px in a letter row {np.mean(sh):.1%}; letters {sum(r["letters"] for r in R)}; pieces an outline {np.mean(P):.1f}; ink px laid {sum(r["ink_px"] for r in R):,}; empty px, most {max(r["empty"] for r in R)}'); print(sum(ok), 'of', len(ok)); sys.exit(0 if all(ok) else 1)


if __name__ == '__main__': {'make': make, 'check': check}[sys.argv[1]](*sys.argv[2:])

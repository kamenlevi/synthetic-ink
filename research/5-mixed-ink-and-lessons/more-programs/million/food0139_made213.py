"""lab million food0139.py: food256.py's maker on windows of 0139 in the trainer's own form (scale128/atra/v9.py: v0.npy scan with closed px 0, b0.npy labels already moved onto the ink, m0.npz letters by strength). 0139's ink on 0139's papyrus only. THIS MAC ONLY.
What differs from food256.py: a place = a whole PIECE, so ink never lands on the piece it came from; only letters of middle and strong ink give ink (class 1 and 2); no piece holds a blank px; pieces are larger: of 24 middles the one with most still uncovered is taken, and a piece must fill at least 45 % of what it could while the work is young.
  food0139.py make DIR LIST ROWS SEED OUT     DIR holds v0, b0, m0, names; LIST = names that may be used, one a line
  food0139.py check DIR LIST OUT"""
import os, sys, json, time; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import food256 as F, numpy as np, cv2; M, N, W, E, D, RIM, CAP = F.M, F.N, F.W, F.E, F.D, F.RIM, F.CAP; md5 = F.md5
CLOSED_WORDS = ('PHercParis4', 'PHerc1667', 'PHerc0211', 'PHerc0343')


scan = lambda d: f'{d}/v0.npy' if os.path.exists(f'{d}/v0.npy') else f'{d}/v.npy'


def source(d, lst):
    J = json.load(open(f'{d}/names.json')); L = open(lst).read().split(); nm = [str(q['name']) for q in J]; assert len(set(L)) == len(L) and set(L) <= set(nm), 'a name that isn\'t in the folder'; assert all(q.get('sample', 'PHerc0139') == 'PHerc0139' for q in J if str(q['name']) in L), 'not 0139'; r = [nm.index(w) for w in sorted(L)]; return [nm[i] for i in r], np.array(r), [str(J[i]['seg']) for i in r]


class Bank:
    def __init__(s, d, lst):
        s.names, s.row, s.seg = source(d, lst); s.n = len(s.row); s.V = np.load(scan(d), mmap_mode='r'); s.base = F.ptr(s.V); b = np.load(f'{d}/b0.npy', mmap_mode='r'); m = np.load(f'{d}/m0.npz'); assert s.V.dtype == np.uint8 and s.V.shape[1:] == (17, W, W) and s.V.flags['C_CONTIGUOUS']; s.q = np.tile(np.float32([105, 1]), (s.n, 1)); _, s.pl = np.unique(s.seg, return_inverse=True); inv = {int(r): i for i, r in enumerate(s.row)}; ink = np.zeros((s.n, W * W), bool); s.letters = 0
        for c in (1, 2):
            for w, a, z in zip(m[f'w0_{c}'], m[f'e0_{c}'][:-1], m[f'e0_{c}'][1:]):
                if int(w) in inv: ink[inv[int(w)], m[f'q0_{c}'][a:z]] = True; s.letters += 1
        ink = ink.reshape(s.n, W, W); s.sd = np.empty((s.n, W, W), np.int8); s.y = np.empty((s.n, W, W), np.uint8); s.bad = np.zeros((s.n, W, W), bool); s.low = np.zeros((s.n, 256, 256), np.uint8); s.sd4 = np.zeros((s.n, 256, 256), np.int8); s.spot = np.zeros((s.n, 193, 193), bool); s.shapes = []
        box = lambda v: (lambda c: c[64:, 64:] - c[:-64, 64:] - c[64:, :-64] + c[:-64, :-64])(np.pad(v.reshape(256, 4, 256, 4).sum((1, 3)).astype(np.int64).cumsum(0).cumsum(1), ((1, 0), (1, 0))))
        for i, r in enumerate(s.row):
            if i % 10 == 0: F.drop(s.V, b)
            s.bad[i] = (np.asarray(s.V[r]) == 0).any(0); y = s.y[i] = np.array(b[r]); k = ink[i] & (y == 1) & ~s.bad[i]; bare = (y == 0) & ~s.bad[i]; anyink = (y == 1) | (y == 255) & ~s.bad[i]
            s.sd[i] = (np.clip(M.signed(k), -CAP, RIM) * 8).round(); s.sd4[i] = s.sd[i][2::4, 2::4]; away = cv2.distanceTransform((y != 1).astype(np.uint8), cv2.DIST_L2, 5) >= 8; s.low[i] = np.rint(cv2.resize((bare & away).astype(np.float32), (256, 256), interpolation=cv2.INTER_AREA) * 255)
            s.spot[i] = (box(y == 1) == 0) & (box(bare) >= N * N // 2) & (box(s.bad[i]) == 0)
            n, l, st, _ = cv2.connectedComponentsWithStats(k.astype(np.uint8), connectivity=8)
            for j in range(1, n):
                x, yy, a, h, m_ = st[j]
                if x < 2 or yy < 2 or x + a > W - 2 or yy + h > W - 2 or max(a, h) > 230 or m_ < 1200: continue
                s.shapes.append((M.signed(np.pad(l[yy:yy + h, x:x + a] == j, 12)).clip(-60, 60).astype(np.float32), i))
        s.ink = M.Ink(s.sd); s.at2 = np.argwhere(s.spot); F.drop(s.V, b)


class Plan(F.Plan):
    LEAST = 1200


def make(d, lst, rows, seed, dst):
    F.EXT_YES = os.environ['ALLOWED_BY']; names, _, seg = source(d, lst); F.windows = lambda f: (names, 0); F.Bank = lambda n: Bank(d, lst); F.Plan = Plan; F.LARGE = True; F.WHAT = 'pieces of real 0139 ink on 0139 papyrus; raw grey as in the scan; THIS MAC ONLY'; F.SOFT = False; F.make(lst, rows, seed, dst)


def check(d, lst, dst):
    """from the files alone"""
    ok = []; tell = lambda m, c: (ok.append(bool(c)), print('PASS' if c else 'FAIL', m, flush=True)); I = json.load(open(f'{dst}/INFO.json')); R = json.load(open(f'{dst}/RECIPES.json')); tell('md5 of all files', all(md5(f'{dst}/{f}') == k for f, k in (*I['md5'].items(), ('RECIPES.json', I['recipes_md5'])))); names, row, seg = source(d, lst); pl, at = dict(zip(names, seg)), dict(zip(names, row)); use = {w for r in R for w in [g[0] for g in r['ground']] + [p[0] for p in r['pieces']] + [p[4] for p in r['pieces']]}; tell(f'{len(use)} windows on {len({pl[w] for w in use})} pieces, all in the list', use <= set(names)); tell('letter and twin on two different pieces of papyrus, nothing from either ground\'s piece', all(pl[r['ground'][0][0]] != pl[r['ground'][1][0]] and not {pl[g[0]] for g in r['ground']} & {pl[p[k]] for p in r['pieces'] for k in (0, 4)} for r in R))
    XX, YY = ([np.load(f'{dst}/{k}{e}.npy', mmap_mode='r') for e in ('', '_bare')] for k in 'vb'); V, B = np.load(scan(d), mmap_mode='r'), np.load(f'{d}/b0.npy', mmap_mode='r'); g = np.random.default_rng(1); a = b = c = e = 0; sh = []
    for i in sorted(g.choice(len(R), min(150, len(R)), replace=False)):
        r = R[i]; F.drop(*XX, *YY, V, B); y1, y2 = (np.array(v[i]) for v in YY); far = M.dist(y1 != 1) > RIM + 4
        for j, (n, u, v) in enumerate(r['ground']): x = np.array(XX[j][i]); q = np.array(V[at[n], :, u:u + N, v:v + N]); l = np.array(B[at[n], u:u + N, v:v + N]); ch = (x != q).any(0); b += int((l == 1).any()); e += int((x == 0).all(0).any()); a += int((ch & far & (y1 == 0)).sum()) if j == 0 else 0
        c += int((y1 == 1).sum() < 300 or (y2 == 1).any()); sh.append((y1 == 1).mean())
    tell(f'ground unchanged wherever a letter row says bare ({a} px), no real ink on any ground ({b}), no blank px ({e}), 300 ink px in each letter row and none in a twin ({c})', a == b == c == e == 0); P = [len(r['pieces']) / len(r['parts']) for r in R]; print(f'ink px in a letter row {np.mean(sh):.1%}; letters {sum(r["letters"] for r in R)}; pieces an outline {np.mean(P):.1f}; ink px laid {sum(r["ink_px"] for r in R):,}; empty px, most {max(r["empty"] for r in R)}'); print(sum(ok), 'of', len(ok)); sys.exit(0 if all(ok) else 1)


if __name__ == '__main__': {'make': make, 'check': check}[sys.argv[1]](*sys.argv[2:])

"""food_0139.py (lab moveteach): the same as food.py d67ff8cf, for PHerc 0139: whole real letters of 0139 moved to other bare papyrus of 0139, with bare twins, raw grey. This Mac only.
Letters: the marks behind the 213 clear cuts of lab endless's bank (these are cuts of 114 different marks, 22 Dec 14:15; those over 60,000 px left out) (BANK_0139.npz 7ee2acbc: 22 windows, 21 places, all in the checker's donor list), public labels moved onto the ink window by window as join139.py fc5574bc does it (lab ink139's OFFSET_0139.json). Ink, new papyrus and bare patches from these 22 windows alone; no Paris 4, no 0211. soft = false.
"""
import sys, os, json, re; sys.path[:0] = ['LABS/moveteach/code', 'LABS/endless/code', 'LABS/fine/code']
import food as F, own as OW, numpy as np, cv2, join139 as J9, scroll as S9
stop = lambda t: sys.exit(f'REFUSED: {t}'); F.md5f(F.__file__) == 'd67ff8cfde1915904013fd2df22c82be' or stop('food.py changed'); BANK_MD5 = '7ee2acbc9336a82facbe39429f9b2703'; F.md5f(J9.BANK) == BANK_MD5 or stop('the bank changed'); F.md5f(J9.__file__) == 'fc5574bc7c78175f625ae2248015bd26' or stop('join139.py changed')
Z = np.load(J9.BANK); OK = {l.split('\t')[0] for l in open(J9.STOCK).read().splitlines()[1:] if '\tPHerc0139\t' in l}; F.WIN = sorted(Z['wins'].astype(str)); set(F.WIN) <= OK or stop('a window is not in the donor list'); F.PIN = BANK_MD5; STORE = sorted(set(Z['store'].astype(str))); assert len(STORE) == 1; F.FLOOR = 48          #
W, RIM = F.W, F.RIM; MAX = 60000          # px: larger marks are several letters and damage run together in the public map, up to a quarter of a window


READ = OW.read_('pack1', F.WIN)


class Stock(F.Stock):
    def __init__(s):
        mv = json.load(open(f'{J9.I9}/out/OFFSET_0139.json'))['windows']; src = {w: q for w, sc, m, q in S9.windows() if sc == 'PHerc0139' and w in F.WIN}; s.V = np.load(STORE[0], mmap_mode='r'); s.place = dict(zip(Z['wins'].astype(str), Z['wplace'].astype(str))); s.bare, s.low, s.row, s.hole, s.C, s.L, s.bad = {}, {}, {}, {}, {}, {}, {}; row = dict(zip(Z['wins'].astype(str), Z['srow'].tolist())); read = F.O.rows(STORE[0]); win, yx = Z['win'].astype(str), Z['yx']
        for j, w in enumerate(Z['wins'].astype(str)):
            t, P = S9.tp(src[w]); a, b = mv[w]['move']; H, X = t.shape; assert (H, X) == (W, W); m = np.full_like(t, 100); m[:H - a, :X - b] = t[a:, b:]; s.row[w] = row[w]; V = read(row[w]); s.hole[w] = (V == 0).all(0); s.bare[w] = (m <= 64) & (t <= 64) & (cv2.distanceTransform((m < 64).astype(np.uint8), cv2.DIST_L2, 5) >= 8) & P.astype(bool) & ~s.hole[w] & READ[w]; low = np.rint(cv2.resize(((m <= 64) & (t <= 64) & (cv2.distanceTransform((m < 64).astype(np.uint8), cv2.DIST_L2, 5) >= 8) & P).astype(np.float32), (256, 256), interpolation=cv2.INTER_AREA) * 255); assert np.abs(low - Z['low'][j]).max() <= 1, f'{w}: not the bank\'s bare px'
            k3 = np.ones((3, 3), np.uint8); s.bad[w] = s.hole[w] | (cv2.dilate(cv2.morphologyEx((V == 0).any(0).astype(np.uint8), cv2.MORPH_OPEN, k3), np.ones((9, 9), np.uint8)) > 0)          # patches of px with a layer missing, 4 px wider; single dark specks stay
            s.low[w] = cv2.resize(s.bare[w].astype(np.float32), (256, 256), interpolation=cv2.INTER_AREA); s.low[w][cv2.resize(s.bad[w].astype(np.float32), (256, 256), interpolation=cv2.INTER_AREA) > 0] = -1000          # so no outline, laid or taken, ever fits over one
            _, C, box, _ = cv2.connectedComponentsWithStats((m >= 128).astype(np.uint8), connectivity=8); s.C[w] = np.zeros((W, W), np.uint8); n = 0; seen = set()
            for i in np.flatnonzero(win == w):
                c = int(C[tuple(yx[i])])
                if not c or c in seen or box[c][4] > MAX: continue
                seen.add(c); x, y, e, h, k = box[c]; q = np.s_[y:y + h, x:x + e]; n += 1; s.C[w][q][C[q] == c] = n; s.L[len(s.L)] = dict(c=n, box=(int(y), int(x), int(h), int(e)), px=int(k), win=w, whole=max(h, e) <= 200 and min(y, x, W - y - h, W - x - e) > RIM)

    def cut(s, w, y, x, h, b):
        s.n = getattr(s, 'n', 0) + 1
        if s.n % 100 == 0: s.V = np.load(STORE[0], mmap_mode='r')
        return np.array(s.V[s.row[w], :, y:y + h, x:x + b])


plan0 = OW.plan2(F, {w: w.split('_')[2] for w in F.WIN})


SC = np.load('LABS/moveteach/out/SCAN_old22.npz'); list(SC['names'].astype(str)) == F.WIN or stop('SCAN_old22 has other windows'); PL_ = dict(zip(Z['wins'].astype(str), Z['wplace'].astype(str))); NEAR = (SC['d'] < 135) | np.array([[PL_[a] == PL_[b] for b in F.WIN] for a in F.WIN])          # t_old22.py: pieces of 0139 overlap in the scan; no letter on papyrus nearer than 135 voxels to its own


class Place:
    def __init__(s, i): s.i = i
    def __eq__(s, o): return isinstance(o, Place) and bool(NEAR[s.i, o.i])
    __hash__ = None


def fix(d, rows):
    """new letters into these crops of a folder that nobody has loaded yet (as food_pack.py's fix)"""
    S = Stock(); P, _ = plan(S, 1390 + 900, len(rows)); A = {k: np.load(f'{d}/{k}.npy', mmap_mode='r+') for k in ('v', 'b', 'v_bare', 'b_bare')}; Q = dict(np.load(f'{d}/LETTERS.npz')); ix = {w: i for i, w in enumerate(Q['windows'].astype(str))}; L = Q['laid'][~np.isin(Q['laid'][:, 0], rows)]; new = []
    for i, q in zip(rows, P):
        A['v'][i], A['b'][i], A['v_bare'][i], A['b_bare'][i] = F.paint(S, q); Q['crop'][i] = (ix[q[0]], q[1], q[2]); new += [(i, p['k'], ix[S.L[p['k']]['win']], y, x, ix[pw], py, px, p['sy'], p['sx'], *p['K'].shape) for p, y, x, pw, py, px in q[3]]
    [a.flush() for a in A.values()]; Q['laid'] = np.concatenate([L, np.array(new, np.int32)]); Q['laid'] = Q['laid'][np.argsort(Q['laid'][:, 0], kind='stable')]; np.savez_compressed(f'{d}/LETTERS.npz', **Q); f = f'{d}/INFO.json'; I = json.load(open(f)); u = np.unique(Q['laid'][:, 1], return_counts=True)[1].astype(float); I['md5'] = {k: F.md5f(f'{d}/{k}.npy') for k in ('v', 'b', 'v_bare', 'b_bare', 'pair')}
    I.update(letters_laid=len(Q['laid']), different_letters=len(u), worth_equal_letters=round(float(u.sum() ** 2 / (u ** 2).sum()), 1), most_used=int(u.max()), least_used=int(u.min()), ink_px=int((A['b'] == 1).sum()), bare_px_twin=int((A['b_bare'] == 0).sum()), relaid_rows=I.get('relaid_rows', []) + [int(r) for r in rows], code2='food_0139.py ' + F.md5f(__file__)); json.dump(I, open(f, 'w'), indent=1); print({k: v for k, v in I.items() if k not in ('md5', 'what', 'rule')})


def plan(S, shard, n):
    """food.py's plan; while it looks for places, px with a missing layer count as holes for ink and patch"""
    h, p = S.hole, S.place; S.hole = S.bad; S.place = {w: Place(i) for i, w in enumerate(F.WIN)}; o = plan0(S, shard, n); S.hole, S.place = h, p; return o


F.plan = plan; F.Stock = Stock; F.print = lambda *a, **k: print(*[str(x).replace('the 180 training windows of half P4A', "the 22 windows of 0139 in lab endless's bank") for x in a], **k)


def make(shard, n, d):
    G = 'LABS/moveteach/GO_0139.txt'; os.path.exists(G) and re.search(r'^2026-12-2\d [\d:]+ \[the judge\] -> [^\n]*MOVETEACH[^\n]*YES', open(G).read(), re.M) or stop("no line of the judge in GO_0139.txt"); F.make(1390 + shard, n, d); f = f'{d}/INFO.json'; I = json.load(open(f)); I.update(name='moved139', what='real letters of PHerc 0139 moved whole to other bare papyrus of 0139; twin: bare papyrus in the same outlines', soft=False, windows_list=f'BANK_0139.npz {BANK_MD5}', code2='food_0139.py ' + F.md5f(__file__), labels='public, moved onto the ink by OFFSET_0139.json', own_py=F.md5f(OW.__file__), rule='ground called bare and bare patches only where the label map was really made (LABELSCAN_0139 95acf0ad, 2 cells off); bare patch from the own window where there is room; ink never within 130 voxels of its own papyrus in the scan (SCAN_old22.npz)'); json.dump(I, open(f, 'w'), indent=1); print({k: v for k, v in I.items() if k not in ('donors', 'grounds', 'patches', 'md5')})


if __name__ == '__main__':
    if sys.argv[1] == 'test':
        Q = np.load(f'{sys.argv[2]}/LETTERS.npz'); S = Stock(); w = Q['windows'].astype(str); bad = 0
        for i, k, dw, y, x, pw, py, px, sy, sx, h, e in Q['laid']: on = S.look(int(k), sy, sx, h, e)[1] < F.FADE; c = Q['crop'][i]; bad += any((S.bad[w[a]][b:b + h, d:d + e] & on).any() for a, b, d in ((dw, sy, sx), (pw, py, px), (c[0], c[1] + y, c[2] + x)))
        print('PASS' if not bad else 'FAIL', 'no letter, patch or spot has a layer missing', len(Q['laid']), 'letters, bad', bad); bad and sys.exit(1)
    if sys.argv[1] == 'make': make(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
    elif sys.argv[1] == 'fix': fix(sys.argv[2], [int(v) for v in sys.argv[3:]])
    elif sys.argv[1] == 'test': F.test(sys.argv[2])
    else:          # nothing is stored
        S = Stock(); px = np.array([l['px'] for l in S.L.values()]); Q, use = plan(S, 1390, int(sys.argv[2])); z = sum(len(q[3]) for q in Q); print(len(S.L), 'letters,', sum(l['whole'] for l in S.L.values()), 'small and whole; px', np.percentile(px, [0, 50, 100]), 'sum', px.sum() / 1e6, '|', len(Q), 'crops with', z, 'letters, given up', sum(S.miss.values()), '| sure bare', round(np.mean([b.mean() for b in S.bare.values()]), 3)); v, l, b, m = F.paint(S, Q[0]); print(v.shape, (l == 1).mean(), (m == 0).mean(), (v != b).any(0).mean())

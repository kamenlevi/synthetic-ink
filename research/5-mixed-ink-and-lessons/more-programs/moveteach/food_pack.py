"""food_pack.py (lab moveteach): food.py d67ff8cf for any window pack in the form of scale128/atra/v9.py (v*.npy, b0.npy, m0.npz, names.json): its whole real marks moved to other bare papyrus OF THE SAME PACK, with bare twins, raw grey. This Mac only.
PACK new213 = 535 marks of PHerc 0139 in 213 further windows (lab realp4 22 Dec 14:29:58); p0500_42 = 97 marks of PHerc 0500P2 in 42 windows (14:55:16). Labels as in the pack (moved onto the ink there). Ink, papyrus and patches from that pack alone; no letter, patch or spot where a layer is missing or blanked; never back on the same PIECE (the judge 14:34:55), nor on any window that shows papyrus nearer than 135 voxels in the scan (out/SCAN_<pack>.npz of scanplace.py: several pieces are the same sheet rendered twice; the judge 15:24:46: at least 130 px). Different marks are counted in the scan (out/SAMEMARK_<pack>.npy of t_samemark.py).
"""
import sys, os, json, re; sys.path[:0] = ['LABS/moveteach/code']; import food as F, own as OW, numpy as np, cv2
stop = lambda t: sys.exit(f'REFUSED: {t}'); F.md5f(F.__file__) == 'd67ff8cfde1915904013fd2df22c82be' or stop('food.py changed'); W, RIM, HRE = F.W, F.RIM, 'LABS/moveteach'; R = 'DISK/Prizes/atra9'
PACKS = {'new213': dict(v='v.npy', md5=dict(v='bf6b2e135e4e6c3bc3067a5da3161c6d', b='74252633c770788d10fe7b07d36553e6', m='d235d55ed224f9aeae6822c50786b537', n='e551a40f9e525fa54318e2e5ac235fb5'), sample='PHerc0139', name='moved139n', shard=2130, eword='0139\'s 213 (NEW213.txt'), 'p0500_42': dict(v='v0.npy', md5=dict(v='7be678db6768591b0bc82f0060b02f5d', b='22b233a651e03ab1d058f0ea9eced43c', m='92460a47d203d8207998371afb236283', n='02c26af2e5a3211a49884428d3ae692e'), sample='PHerc0500P2', name='moved0500', shard=5000, eword="0500P2's windows once the checker has passed them")}
NAME = sys.argv[1]; Q = PACKS[NAME]; D = f'{R}/{NAME}'; FILES = dict(v=f'{D}/{Q["v"]}', b=f'{D}/b0.npy', m=f'{D}/m0.npz', n=f'{D}/names.json'); all(F.md5f(FILES[k]) == Q['md5'][k] for k in 'bmn') or stop('the pack changed')
NM = json.load(open(FILES['n'])); all(q['sample'] == Q['sample'] for q in NM) or stop('another scroll in the pack'); F.WIN = [q['name'] for q in NM]; assert len(set(F.WIN)) == len(F.WIN); F.PIN = f'{NAME}/names.json {Q["md5"]["n"]}'; F.FLOOR = 48          #
MAX = 60000; k3, k9 = np.ones((3, 3), np.uint8), np.ones((9, 9), np.uint8); quart = lambda a: cv2.resize(a.astype(np.float32), (256, 256), interpolation=cv2.INTER_AREA)


SC = np.load(f'{HRE}/out/SCAN_{NAME}.npz'); list(SC['names'].astype(str)) == F.WIN or stop('SCAN file of another pack'); SEG = np.array([q['seg'] for q in NM]); NEAR = (SC['d'] < 135) | (SEG[:, None] == SEG); SAME = np.load(f'{HRE}/out/SAMEMARK_{NAME}.npy'); OUT_ = json.load(open('LABS/food/out/PATCHES_MY_FOOD.json'))[NAME]['marks_in_them']          # marks cut out of patches over 60,000 px in the public map: no letters (the judge 14:20:33, the checker 15:48:05); the pack lists their parts as marks
READ = OW.read_('new213', F.WIN) if NAME == 'new213' else None


class Place:
    """two windows are the same place if one letter could lie on its own papyrus there"""
    def __init__(s, i): s.i = i
    def __eq__(s, o): return isinstance(o, Place) and bool(NEAR[s.i, o.i])
    __hash__ = None


class Stock(F.Stock):
    def __init__(s):
        s.V = np.load(FILES['v'], mmap_mode='r'); B = np.load(FILES['b'], mmap_mode='r'); M = np.load(FILES['m']); s.place = {q['name']: str(q['seg']) for q in NM}; s.bare, s.low, s.row, s.hole, s.C, s.L, s.bad = {}, {}, {}, {}, {}, {}, {}; read = F.O.rows(FILES['v']); n = np.zeros(len(NM), int); s.odd = 0; g = -1
        for i, w in enumerate(F.WIN):
            V, b = read(i), np.array(B[i]); s.row[w] = i; s.hole[w] = (V == 0).all(0); s.bare[w] = (b == 0) & ~s.hole[w] & (READ[w] if READ else True); s.bad[w] = s.hole[w] | (cv2.dilate(cv2.morphologyEx((V == 0).any(0).astype(np.uint8), cv2.MORPH_OPEN, k3), k9) > 0); s.low[w] = quart(s.bare[w]); s.low[w][quart(s.bad[w]) > 0] = -1000; s.C[w] = np.zeros((W, W), np.uint8)
        for c in range(3):
            w_, e_, q_ = (M[f'{k}0_{c}'] for k in 'weq')
            for j, i in enumerate(w_):
                g += 1; p = q_[e_[j]:e_[j + 1]]; y, x = np.divmod(p, W); w = F.WIN[i]; n[i] += 1; assert n[i] < 256; assert (np.array(B[i])[y, x] == 1).all(); s.odd += int((s.C[w][y, x] > 0).any()); s.C[w][y, x] = n[i]; a, d, h, e = int(y.min()), int(x.min()), int(np.ptp(y)) + 1, int(np.ptp(x)) + 1
                if len(p) <= MAX and j not in OUT_[c]: s.L[g] = dict(c=int(n[i]), box=(a, d, h, e), px=len(p), win=w, whole=max(h, e) <= 200 and min(a, d, W - a - h, W - d - e) > RIM, faint=c == 0)

    def cut(s, w, y, x, h, b):
        s.n = getattr(s, 'n', 0) + 1
        if s.n % 100 == 0: s.V = np.load(FILES['v'], mmap_mode='r')
        return np.array(s.V[s.row[w], :, y:y + h, x:x + b])


plan0 = OW.plan2(F, {q['name']: str(q['seg']) for q in NM})


def plan(S, shard, n):
    """food.py's plan; while it looks for places, px with a missing layer count as holes for ink and patch"""
    h, p = S.hole, S.place; S.hole = S.bad; S.place = {w: Place(i) for i, w in enumerate(F.WIN)}; o = plan0(S, shard, n); S.hole, S.place = h, p; return o


F.plan = plan; F.Stock = Stock; F.print = lambda *a, **k: print(*[str(x).replace('the 180 training windows of half P4A', f'the windows of {NAME}') for x in a], **k)


def make(shard, n, d):
    G = f'{HRE}/GO_PACK.txt'; ok = [l for l in open(G).read().split('\n') if re.match(r'2026-12-2\d [\d:]+ \[the judge\] -> [^\n]*MOVETEACH', l) and Q['eword'] in l] if os.path.exists(G) else []; ok or stop(f'no line of the judge that names {NAME} in GO_PACK.txt'); F.md5f(FILES['v']) == Q['md5']['v'] or stop('the scan changed'); F.make(Q['shard'] + shard, n, d); f = f'{d}/INFO.json'; I = json.load(open(f)); I.update(name=Q['name'], what=f'real letters of {Q["sample"]} (pack {NAME}) moved whole to other bare papyrus of the same pack; twin: bare papyrus in the same outlines', soft=False, windows_list=F.PIN, code2='food_pack.py ' + F.md5f(__file__), labels='as in the pack'); json.dump(I, open(f, 'w'), indent=1); count(d)


def count(d):
    f = f'{d}/INFO.json'; I = json.load(open(f)); S = Stock(); Z = np.load(f'{d}/LETTERS.npz'); w = Z['windows'].astype(str); U = {}
    for i, k, dw, y, x, pw, py, px, sy, sx, h, e in Z['laid']: U.setdefault(w[dw], np.zeros((W, W), bool))[sy:sy + h, sx:sx + e] |= S.look(int(k), sy, sx, h, e)[0]
    I.update(marks_in_pack=len(S.L), marks_of_the_pack=int(len(set(Z['laid'][:, 1].tolist()))), different_marks=int(len(set(SAME[Z['laid'][:, 1]].tolist()))), different_marks_in_pack=int(len(set(SAME.tolist()))), different_ink_px=int(sum(u.sum() for u in U.values())), donor_windows=len(U), donor_pieces=len({S.place[q] for q in U}), rule='ink never on its own piece nor within 130 voxels of its own papyrus in the scan; ground called bare and bare patches only where the label map was really made (LABELSCAN_0139 95acf0ad, 2 cells off); bare patch from the own window where there is room', own_py=F.md5f(OW.__file__), patches_from_own_window=round(float((Z['laid'][:, 2] == Z['laid'][:, 5]).mean()), 3), donors=sorted(set(w[Z['laid'][:, 2]].tolist())), grounds=sorted(set(w[Z['crop'][:, 0]].tolist())), patches=sorted(set(w[Z['laid'][:, 5]].tolist()))); json.dump(I, open(f, 'w'), indent=1); print({k: I[k] for k in ('crops', 'letters_laid', 'different_marks', 'worth_equal_letters', 'most_used', 'ink_px', 'different_ink_px', 'donor_windows', 'donor_pieces')})


def fix(d, rows):
    """new letters into these crops of a folder that nobody has loaded yet"""
    S = Stock(); P, _ = plan(S, Q['shard'] + 900 + len(json.load(open(f'{d}/INFO.json')).get('relaid_rows', [])), len(rows)); A = {k: np.load(f'{d}/{k}.npy', mmap_mode='r+') for k in ('v', 'b', 'v_bare', 'b_bare')}; Z = dict(np.load(f'{d}/LETTERS.npz')); ix = {w: i for i, w in enumerate(Z['windows'].astype(str))}; L = Z['laid'][~np.isin(Z['laid'][:, 0], rows)]; new = []
    for i, q in zip(rows, P):
        A['v'][i], A['b'][i], A['v_bare'][i], A['b_bare'][i] = F.paint(S, q); Z['crop'][i] = (ix[q[0]], q[1], q[2]); new += [(i, p['k'], ix[S.L[p['k']]['win']], y, x, ix[pw], py, px, p['sy'], p['sx'], *p['K'].shape) for p, y, x, pw, py, px in q[3]]
    [a.flush() for a in A.values()]; Z['laid'] = np.concatenate([L, np.array(new, np.int32)]); Z['laid'] = Z['laid'][np.argsort(Z['laid'][:, 0], kind='stable')]; np.savez_compressed(f'{d}/LETTERS.npz', **Z); f = f'{d}/INFO.json'; I = json.load(open(f)); u = np.unique(Z['laid'][:, 1], return_counts=True)[1].astype(float); I['md5'] = {k: F.md5f(f'{d}/{k}.npy') for k in ('v', 'b', 'v_bare', 'b_bare', 'pair')}
    I.update(letters_laid=len(Z['laid']), different_letters=len(u), worth_equal_letters=round(float(u.sum() ** 2 / (u ** 2).sum()), 1), most_used=int(u.max()), least_used=int(u.min()), ink_px=int((A['b'] == 1).sum()), bare_px_twin=int((A['b_bare'] == 0).sum()), relaid_rows=I.get('relaid_rows', []) + [int(r) for r in rows], code2='food_pack.py ' + F.md5f(__file__)); json.dump(I, open(f, 'w'), indent=1); count(d)


def test(d):
    Z = np.load(f'{d}/LETTERS.npz'); S = Stock(); w = Z['windows'].astype(str); bad = 0
    for i, k, dw, y, x, pw, py, px, sy, sx, h, e in Z['laid']: on = S.look(int(k), sy, sx, h, e)[1] < F.FADE; c = Z['crop'][i]; bad += any((S.bad[w[a]][b:b + h, q:q + e] & on).any() for a, b, q in ((dw, sy, sx), (pw, py, px), (c[0], c[1] + y, c[2] + x)))
    print('PASS' if not bad else 'FAIL', 'no letter, patch or spot has a layer missing', len(Z['laid']), 'letters, bad', bad); bad and sys.exit(1); B = np.load(FILES['b'], mmap_mode='r'); big, inside = 0, 0
    for i in sorted(set(Z['laid'][:, 2].tolist())):
        _, C, box, _ = cv2.connectedComponentsWithStats((np.array(B[F.WIN.index(w[i])]) == 1).astype(np.uint8), connectivity=8); c = np.flatnonzero(box[1:, 4] > MAX) + 1; big += len(c)
        if len(c):
            for k in set(Z['laid'][Z['laid'][:, 2] == i, 1].tolist()): m = S.C[w[i]] == S.L[k]['c']; inside += bool(np.isin(C[m], c).any())
    print('PASS' if not inside else 'FAIL', f'no laid mark is part of a patch over {MAX} px in the pack\'s own label', big, 'patches in the donor windows, marks from them', inside); inside and sys.exit(1); del S; F.test(d)


def grey():
    """air (lowest 5 %) and papyrus (highest 40 %, its middle) of every window's sure bare px: are the windows equally bright? Raw grey may be laid down only if so"""
    S = Stock(); r = []
    for w in F.WIN:
        k = S.bare[w] & ~S.bad[w]
        if k.sum() < 20000: continue
        v = np.sort(np.array(S.V[S.row[w], :, ::4, ::4])[:, k[::4, ::4]].ravel()); r.append((w.split('_')[1], v[int(.05 * len(v))], v[int(.8 * len(v))], v[len(v) // 2]))
    a = np.array([q[1:] for q in r], float); print(len(r), 'windows; air, papyrus, middle: 5, 50, 95 %', np.percentile(a, [5, 50, 95], axis=0).round(0).tolist(), '| likeness air-papyrus', np.corrcoef(a[:, 0], a[:, 1])[0, 1].round(2)); seg = sorted({q[0] for q in r}); print({s: np.median([q[1:] for q in r if q[0] == s], axis=0).round(0).astype(int).tolist() for s in seg})


if __name__ == '__main__':
    c = sys.argv[2]
    if c == 'make': make(int(sys.argv[3]), int(sys.argv[4]), sys.argv[5])
    elif c == 'test': test(sys.argv[3])
    elif c == 'grey': grey()
    elif c == 'fix': fix(sys.argv[3], [int(v) for v in sys.argv[4:]] if sys.argv[4] != 'all' else list(range(len(np.load(f'{sys.argv[3]}/pair.npy')))))
    elif c == 'patchrows':          # crops of a folder that hold a mark from a patch
        M = np.load(FILES['m']); n0 = np.cumsum([0] + [len(M[f'w0_{c}']) for c in range(3)]); out = [int(n0[c] + j) for c in range(3) for j in OUT_[c]]; L = np.load(f'{sys.argv[3]}/LETTERS.npz')['laid']; print(*sorted(set(L[np.isin(L[:, 1], out), 0].tolist())))
    else: S = Stock(); px = np.array([l['px'] for l in S.L.values()]); P, use = plan(S, Q['shard'], int(sys.argv[3])); z = sum(len(q[3]) for q in P); print(len(S.L), 'marks,', sum(l['whole'] for l in S.L.values()), 'small and whole,', sum(l['faint'] for l in S.L.values()), 'faint, overlapping', S.odd, '; px', np.percentile(px, [0, 50, 100]), 'sum', px.sum() / 1e6, '|', len(P), 'crops with', z, 'letters, different', (use > 0).sum(), 'given up', sum(S.miss.values()), len(S.miss), '| sure bare', round(np.mean([b.mean() for b in S.bare.values()]), 3))

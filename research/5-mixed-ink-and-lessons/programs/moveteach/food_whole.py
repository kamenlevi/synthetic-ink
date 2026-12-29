"""food_whole.py (lab moveteach): food_pack.py with WHOLE marks. The packs' own lists (m0.npz) saw a mark along a 192 px grid (lab real3 22 Dec 17:04; t_pieces.py: only 78 of 401 laid ones were whole) and leave more than half of the ink out.
Here a mark = joined ink of the pack's label b0 (8 neighbours), 1,000 to 60,000 px. Which marks are one in the scan: same() by t_samemark.py's rule (another piece: more than a fifth within 10 voxels), stored as out/SAMEWHOLE_<pack>.npy.
Dealt by TRUE mark: every true mark comes equally often, each time in one of its renderings by lot, never twice in a crop. All else (places in the scan, unread papyrus, layers missing, patches from the own window, raw grey, twins, tests) is food_pack.py's.
"""
import sys, inspect, json; sys.path.insert(0, 'LABS/moveteach/code'); import food_pack as G, numpy as np, cv2, os; F, W, RIM, MAX, NAME, HRE = G.F, G.W, G.RIM, G.MAX, G.NAME, G.HRE; LEAST = 1000; SW = f'{HRE}/out/SAMEWHOLE_{NAME}.npy'; OLD = np.load(f'{HRE}/out/OLDMARK_{NAME}.npy') if NAME == 'p0500_42' and sys.argv[2] != 'same' else None          # the checker 22 Dec 17:59:32: the added faint pieces of p0500_42 stay out until shown to be ink; so only marks that hold a piece of the pack's first list (oldmarks.py)


class Stock(F.Stock):
    def __init__(s):
        s.V = np.load(G.FILES['v'], mmap_mode='r'); B = np.load(G.FILES['b'], mmap_mode='r'); s.place = {q['name']: str(q['seg']) for q in G.NM}; s.bare, s.low, s.row, s.hole, s.C, s.L, s.bad = {}, {}, {}, {}, {}, {}, {}; read = F.O.rows(G.FILES['v']); s.odd = s.big = 0; z = -1
        for i, w in enumerate(F.WIN):
            V, b = read(i), np.array(B[i]); s.row[w] = i; s.hole[w] = (V == 0).all(0); s.bare[w] = (b == 0) & ~s.hole[w] & (G.READ[w] if G.READ else True); s.bad[w] = s.hole[w] | (cv2.dilate(cv2.morphologyEx((V == 0).any(0).astype(np.uint8), cv2.MORPH_OPEN, G.k3), G.k9) > 0); s.low[w] = G.quart(s.bare[w]); s.low[w][G.quart(s.bad[w]) > 0] = -1000; s.C[w] = np.zeros((W, W), np.uint8)
            _, C, box, _ = cv2.connectedComponentsWithStats((b == 1).astype(np.uint8), connectivity=8); m = 0; s.big += int((box[1:, 4] > MAX).sum())
            for c in np.flatnonzero((box[1:, 4] >= LEAST) & (box[1:, 4] <= MAX)) + 1: x, y, e, h, k = (int(v) for v in box[c]); m += 1; assert m < 256; q = np.s_[y:y + h, x:x + e]; s.C[w][q][C[q] == c] = m; z += 1; s.L.update({} if OLD is not None and OLD[z] < 0 else {z: dict(c=m, box=(y, x, h, e), px=k, win=w, whole=max(h, e) <= 200 and min(y, x, W - y - h, W - x - e) > RIM, faint=False)})

    cut = G.Stock.cut


def same():
    """which marks are the same ink in the scan -> number of the first of its group, for every mark"""
    a = sys.argv; sys.argv = ['x', os.path.dirname(G.FILES['b']), G.Q['sample'], '-']; import scanplace as SP; sys.argv = a; from scipy.spatial import cKDTree; assert [q['name'] for q in SP.N] == F.WIN
    S = Stock(); P = []; g = list(range(len(S.L))); num = {w: i for i, w in enumerate(F.WIN)}; pairs = 0
    for l in S.L.values(): y, x, h, e = l['box']; yy, xx = np.nonzero(S.C[l['win']][y:y + h, x:x + e][::4, ::4] == l['c']); p = SP.at(G.NM[num[l['win']]], (y + 4 * yy).astype(float), (x + 4 * xx).astype(float)); P.append(p[~np.isnan(p[:, 0])])
    T = [cKDTree(p) if len(p) else None for p in P]; box = [(p.min(0), p.max(0)) if len(p) else None for p in P]
    def root(i):
        while g[i] != i: i = g[i]
        return i
    for i in range(len(P)):
        for k in range(i):
            wi, wk = S.L[i]['win'], S.L[k]['win']
            if wi == wk or G.SC['d'][num[wi], num[wk]] >= 135 or not len(P[i]) or not len(P[k]) or (box[i][0] > box[k][1] + 12).any() or (box[k][0] > box[i][1] + 12).any(): continue
            a, b = (i, k) if len(P[i]) <= len(P[k]) else (k, i); r = 6 if S.place[wi] == S.place[wk] else 10
            if np.mean(T[b].query(P[a], distance_upper_bound=r)[0] < r) > .2: g[root(i)] = root(k); pairs += 1
    R = np.array([root(i) for i in range(len(P))]); np.save(SW, R); px = np.array([l['px'] for l in S.L.values()]); u, n = np.unique(R, return_counts=True); print(NAME, len(R), f'joined marks of {LEAST:,} to {MAX:,} px, larger (left out)', S.big, '| no mesh under', sum(not len(p) for p in P), '| pairs that are one', pairs, '|', len(u), 'DIFFERENT in the scan, largest group', n.max(), f'| ink px {px.sum():,}, of the largest of each group {sum(int(px[R == v].max()) for v in u):,}')


GR = {}


def ready():
    """food.py's plan as it stands on disk (food_pack.py has put its own in its place), with three changes: patch from the own window (own.py's plan2), dealt by true mark, never one true mark twice in a crop. Takes a shard number or a Generator (then all chance comes from it)"""
    import importlib.util; sp = importlib.util.spec_from_file_location('food_first', F.__file__); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); s = inspect.getsource(m.plan); G.SAME = np.load(SW); GR.clear(); [GR.setdefault(int(v), []).append(i) for i, v in enumerate(G.SAME) if OLD is None or OLD[i] >= 0]
    def sub(a, b): nonlocal s; assert s.count(a) == 1, a; s = s.replace(a, b)
    sub("        for _ in range(80):\n            w = WIN[int(r.integers(len(WIN)))]; c =", "        own = S.L[p['k']]['win']; same = [v for v in WIN if PIECE[v] == PIECE[own] and v != own]\n        for t in range(100):\n            w = own if t < 6 else same[int(r.integers(len(same)))] if same and t < 40 else WIN[int(r.integers(len(WIN)))]; c =")
    sub("r = np.random.default_rng([897000, shard]);", "r = shard if isinstance(shard, np.random.Generator) else np.random.default_rng([897000, shard]); KEYS = np.array(sorted(GR));")
    sub("deck += r.permutation(ids).tolist()", "deck += [GR[int(v)][int(r.integers(len(GR[int(v)])))] for v in r.permutation(KEYS)[:150 if r is shard else None]]"); sub("q in [v[0]['k'] for v in laid]", "SAME[q] in [SAME[v[0]['k']] for v in laid]")
    N = dict(F.__dict__); N.update(PIECE={q['name']: str(q['seg']) for q in G.NM}, SAME=G.SAME, GR=GR); exec(s, N); G.Stock = F.Stock = Stock; G.plan0 = N['plan']; return N['plan']


if __name__ == '__main__':
    c = sys.argv[2]
    if c == 'same': same(); sys.exit()
    ready()
    def more(d):
        f = f'{d}/INFO.json'; I = json.load(open(f)); k = np.load(f'{d}/LETTERS.npz')['laid'][:, 1]; u = np.unique(G.SAME[k], return_counts=True)[1].astype(float); I.update(what=I['what'].replace('real letters', 'whole real marks (joined ink of the label, 1,000 to 60,000 px)'), code3='food_whole.py ' + F.md5f(__file__), worth_in_scan=round(float(u.sum() ** 2 / (u ** 2).sum()), 1), most_used_in_scan=int(u.max()), different_marks_in_pack=len(GR), only_old_marks=OLD is not None); json.dump(I, open(f, 'w'), indent=1); print({q: I[q] for q in ('crops', 'letters_laid', 'different_marks', 'different_marks_in_pack', 'worth_in_scan', 'most_used_in_scan', 'different_ink_px', 'donor_windows', 'donor_pieces')})
    if c == 'make': G.make(int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]); more(sys.argv[5])
    elif c == 'fix': d = sys.argv[3]; G.fix(d, list(range(len(np.load(f'{d}/pair.npy')))) if sys.argv[4] == 'all' else [int(v) for v in sys.argv[4:]]); more(d)
    elif c == 'info': more(sys.argv[3])
    elif c == 'test': G.test(sys.argv[3])
    elif c == 'dry':
        S = Stock(); P, use = G.plan(S, G.Q['shard'], int(sys.argv[3])); k = [p[0]['k'] for q in P for p in q[3]]; u = np.unique(G.SAME[k], return_counts=True)[1].astype(float); print(len(S.L), 'marks,', len(GR), 'different,', sum(l['whole'] for l in S.L.values()), 'small |', len(P), 'crops with', len(k), 'letters of', len(u), 'different marks, worth', round(float(u.sum() ** 2 / (u ** 2).sum()), 1), 'most used', int(u.max()), '| never laid', len(GR) - len(u), '| patch from the own window', round(float(np.mean([p[3] == S.L[p[0]['k']]['win'] for q in P for p in q[3]])), 2))

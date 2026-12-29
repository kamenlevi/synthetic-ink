"""curve.py (lab copy, 23 Dec 2026): the food of THE CURVE: one stranger's few strokes as they are (arm 1), and with n times as many made ones (arm n). Labels and places only: no net, no scan is looked at.
  curve.py SPEC OUT        SPEC: updates, seed, arms [1, 128, 8], real {v, b, frame, um, roll, strokes}, made {v, b, um, roll, home}, base (a list of lab grow's whose public rows are the other rolls)
  -> OUT/ARM_n/LIST.json + PLAN.npy for copyw's run
EVERY UPDATE 16 crops; over the lesson 'share' (.40, as the test rules and 319) of them from the roll, half with its ink, half of its papyrus shown to be bare, exact to one crop at any moment; the rest other rolls (base's rows, in their order). BETWEEN THE ARMS ONLY THE INK CROPS DIFFER: bare crops, other rolls, turns, mirrors and the places in the update are the same, row for row.
ARM 1   the real strokes alone, dealt evenly by stroke, each time at another place of its crop places
ARM n   the made pack holds crops that carry one made stroke each, 'home' = the real stroke whose ink it is. n x strokes of them, as even over the homes as they come, and every third ink crop a real stroke in its place, the same ones as in arm 1; dealt so that none comes a second time before all have come once"""
import os, sys, json, hashlib; import numpy as np; from scipy import ndimage as nd; T, RIM, G = 128, 16, 8
md5 = lambda p: hashlib.file_digest(open(p, 'rb'), 'md5').hexdigest()
def places(b, frame=None):
    """b (n, H, W): 1 ink, 0 bare, 255 unknown -> per joined stroke of 200 px or more its places (window, y, x) with 150 px of it in the inner 96, and the bare places (no ink in the field, 1,000 bare px)"""
    I, B = [], []; box = lambda m: (lambda c: (lambda y, x: c[y + 112][:, x + 112] - c[y + 16][:, x + 112] - c[y + 112][:, x + 16] + c[y + 16][:, x + 16])(np.arange(0, m.shape[0] - T + 1, G), np.arange(0, m.shape[1] - T + 1, G)))(np.pad(m.astype(np.int64).cumsum(0).cumsum(1), ((1, 0), (1, 0))))
    for w in range(len(b)):
        l, n = nd.label(b[w] == 1); s = np.bincount(l.ravel()); free = box(b[w] == 0); ink = box(b[w] == 1); q = np.argwhere((ink == 0) & (free >= 1000)) * G; B += [(w, y, x) for y, x in q.tolist()]
        for k in range(1, n + 1):
            if s[k] >= 200: q = np.argwhere(box(l == k) >= 150) * G; len(q) and I.append([(w, y, x) for y, x in q.tolist()])
    return I, B
class Deck:
    """nothing a second time before everything came once"""
    def __init__(s, n, r): s.n, s.r, s.d = n, r, []
    def next(s):
        if not s.d: s.d = s.r.permutation(s.n).tolist()
        return s.d.pop()
def ink_rows(arm, need, I, home, r):
    """-> need rows (pool 0 real / 1 made, window, y, x, stroke)"""
    strokes = Deck(len(I), r); inside = [Deck(len(p), r) for p in I]; real = lambda: (lambda k: (0, *I[k][inside[k].next()], k))(strokes.next()); own = [real() for _ in range(need)]
    if arm == 1: return own
    want = arm * len(I); by = {}; [by.setdefault(int(h), []).append(i) for i, h in enumerate(home)]; q = [r.permutation(v).tolist() for _, v in sorted(by.items())]; pick = []
    while len(pick) < want and any(q): pick += [v.pop() for v in q if v][:want - len(pick)]
    assert len(pick) == want, f'arm {arm} wants {want} made strokes, there are {len(pick)}'; made = Deck(want, r); return [own[j] if j % 3 == 1 else (lambda i: (1, i, 0, 0, int(home[i])))(pick[made.next()]) for j in range(need)]
def main(spec, out):
    Q = json.load(open(spec)); U, seed = Q['updates'], Q['seed']; I, B = places(np.load(Q['real']['b'], mmap_mode='r')); home = np.load(Q['made']['home']); b = json.load(open(Q['base'])); P = np.load(b['plan']); sh = float(Q.get('share', .4)); at = lambda u: int(np.floor(u * 16 * sh / 2 + 1e-9)); NI = np.array([at(u + 1) - at(u) for u in range(U)]); E = np.r_[0, np.cumsum(NI)]; E0 = np.r_[0, np.cumsum(16 - 2 * NI)]; pub = [i for i, d in enumerate(b['pools']) if d['holds_0211'] is False]; old = P[np.isin(P[:, 0], pub)]; old = np.resize(old, (E0[-1], 8))          # a short base begins again; the trainer's own rule (500 updates) looks at that
    r = np.random.default_rng([seed, 1]); d = Deck(len(B), r); bare = [B[d.next()] for _ in range(E[-1])]
    turn = np.concatenate([np.r_[r.permutation(8), r.permutation(8)] for _ in range(U)]); seat = np.concatenate([r.permutation(16) for _ in range(U)]).reshape(U, 16)          # each of the 8 ways twice an update, as the trainer asks
    for arm in Q['arms']:
        k = ink_rows(arm, int(E[-1]), I, home, np.random.default_rng([seed, 2])); O = np.empty((U, 16, 8), np.int32); pos = {p: 2 + i for i, p in enumerate(pub)}
        for u in range(U):
            row = [(a, w, y, x, 0, s) for a, w, y, x, s in k[E[u]:E[u + 1]]] + [(0, *q, 3, -1) for q in bare[E[u]:E[u + 1]]] + [(pos[int(q[0])], *q[1:6].tolist()) for q in old[E0[u]:E0[u + 1]]]
            for j, q in enumerate(row): O[u, seat[u, j], :6] = q
        O = O.reshape(-1, 8); O[:, 6], O[:, 7] = turn // 2, turn % 2; f = f'{out}/ARM_{arm}'; os.makedirs(f); np.save(f'{f}/PLAN.npy', O); name = lambda n, q: dict(name=n, v=q['v'], b=q['b'], um=q['um'], roll=q['roll'], holds_0211=False, even=True, group='stranger', again=0); pools = [name('real', Q['real']), name('made', Q['made'])] + [dict(b['pools'][p], **(dict(again=0) if Q.get('repeat_base') else {})) for p in pub]          # the other rolls keep the trainer's rule: no place twice within 500 updates
        looks = [q for q in b['looks']]; L = []
        for q in looks: z = np.load(q['rows']); assert np.isin(z[:, 0], pub).all(); z = z.copy(); z[:, 0] = [pos[int(p)] for p in z[:, 0]]; g = f'{f}/LOOK_{q["name"]}.npy'; np.save(g, z); L.append(dict(q, rows=g))
        files = {p for q in pools for p in (q['v'], q['b'], q.get('black')) if p} | {f'{f}/PLAN.npy'} | {q['rows'] for q in L}; J = dict(name=f'CURVE_{arm}', made=bool(Q.get('made_up')), rule=Q['rule'], holds_0211=False, seed=seed, updates=U, pools=pools, plan=f'{f}/PLAN.npy', looks=L, code=md5(os.path.abspath(__file__)), md5={p: b['md5'].get(p) or md5(p) for p in sorted(files)}); json.dump(J, open(f'{f}/LIST.json', 'w'), indent=1)
        c = np.bincount([i for a, i, *_ in k if a == 1], minlength=1); print(f'arm {arm}: {len(I)} strokes, {len(k)} ink crops, {sum(a == 0 for a, *_ in k)} of them real, {int((c > 0).sum())} different made ones, each {c[c > 0].min() if c.any() else 0} to {c.max()} times; LIST {md5(f"{f}/LIST.json")}')
if __name__ == '__main__': main(*sys.argv[1:3])

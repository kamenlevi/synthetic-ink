"""curve.py (lab copy, 23 Dec 2026): the food of the DRESS REHEARSAL (the judge's the test rules; shares by the test rules. Labels and places only: no net, no scan is looked at.
  curve.py SPEC OUT        SPEC: updates, seed, share (.40), arms, packs real {v, b}, moved and made {v, b, home}, base (a list of lab grow's whose public rows are the other rolls)
  -> OUT/ARM_x/LIST.json + PLAN.npy for copyw's run
EVERY UPDATE 16 crops; over the lesson 'share' of them from the roll, half with its ink, half bare, exact to one crop at any moment; the rest other rolls (base's rows, in their order)
THE ROLL's INK, slot by slot:   A   in place, moved, in place, moved       B, C   in place, moved, made, made          THE ROLL's BARE the same way: bare papyrus of the pack in place, twins of the moved, twins of the made
So B differs from A in every second crop of the roll and in nothing else: other rolls, turns, mirrors, seats and every first crop are the same, row for row
packs 'moved' and 'made' in lab grow's form: crop 2 j = a stroke, 2 j + 1 = its bare twin; home (n,) = the real stroke whose ink it is. Each comes once before any comes twice; a twin 60 updates or more away from its stroke. C: only 8 made ones a stroke, again and again"""
import os, sys, json, hashlib; import numpy as np; from scipy import ndimage as nd; T, RIM, G = 128, 16, 8
md5 = lambda p: hashlib.file_digest(open(p, 'rb'), 'md5').hexdigest()
def places(b, names=None):
    """b (n, H, W): 1 ink, 0 bare, 255 unknown -> per joined stroke of 200 px or more its places (window, y, x) with 150 px of it in the inner 96, and the bare places (no ink in the field, 1,000 bare px).
    names (y0, x0 of each window on the sheet): windows overlap, so a stroke is one by its place on the SHEET, and a place that two windows show comes once"""
    H, W = b.shape[1:]; o = np.array([(q['y0'], q['x0']) for q in names]) if names else np.array([(0, w * (W + 1)) for w in range(len(b))]); o = o - o.min(0); L = np.zeros(o.max(0) + (H, W), bool)
    for (y, x), a in zip(o, b): L[y:y + H, x:x + W] |= a == 1
    L, _ = nd.label(L); I, B = {}, {}; box = lambda m: (lambda c: (lambda y, x: c[y + 112][:, x + 112] - c[y + 16][:, x + 112] - c[y + 112][:, x + 16] + c[y + 16][:, x + 16])(np.arange(0, m.shape[0] - T + 1, G), np.arange(0, m.shape[1] - T + 1, G)))(np.pad(m.astype(np.int64).cumsum(0).cumsum(1), ((1, 0), (1, 0))))
    for w in range(len(b)):
        a = np.asarray(b[w]); u, v = o[w]; g = L[u:u + H, v:v + W] * (a == 1); s = np.bincount(g.ravel()); free = box(a == 0); ink = box(a == 1); at = lambda y, x: (int(u + y), int(v + x)); [B.setdefault(at(y, x), (w, y, x)) for y, x in (np.argwhere((ink == 0) & (free >= 1000)) * G).tolist()]
        for k in np.flatnonzero(s >= 200):
            if k: [I.setdefault(int(k), {}).setdefault(at(y, x), (w, y, x)) for y, x in (np.argwhere(box(g == k) >= 150) * G).tolist()]
    return [[I[k][p] for p in sorted(I[k])] for k in sorted(I) if I[k]], [B[p] for p in sorted(B)]
class Deck:
    """nothing a second time before everything came once"""
    def __init__(s, n, r): s.n, s.r, s.d = n, r, []
    def next(s):
        if not s.d: s.d = s.r.permutation(s.n).tolist()
        return s.d.pop()
def deal(home, needs, r, most=None):
    """lists of made strokes, 'needs' long, each even over the strokes they come from; none twice before all came once"""
    by = {}; [by.setdefault(int(h), []).append(i) for i, h in enumerate(home)]; q = [r.permutation(v).tolist() for _, v in sorted(by.items())]; need = sum(needs); want = min(need, len(home)) if most is None else min(need, most * len(q)); pick = []
    while len(pick) < want and any(q): pick += [v.pop() for v in q if v][:want - len(pick)]
    assert len(pick) == want, f'{want} wanted, there are {len(pick)}'; d = Deck(want, r); pick += [pick[d.next()] for _ in range(need - want)]; e = np.cumsum([0, *needs]); return [[pick[x] for x in r.permutation(np.arange(e[i], e[i + 1]))] for i in range(len(needs))]
def roll_rows(arm, n, I, B, home, seed):
    """n ink rows and n bare rows (pool 0 real 1 moved 2 made, window, y, x, kind, stroke); by slot j % 4: 0, 2 in place, 1, 3 moved; in B and C 2, 3 made"""
    r = lambda *k: np.random.default_rng([seed, *k]); a, b = [Deck(len(I), r(2, i)) for i in (0, 1)], Deck(len(B), r(3)); inside = [Deck(len(p), r(4, i)) for i, p in enumerate(I)]; ink, bare = [], []; slots = [len(range(i, n, 4)) for i in range(4)]
    M = deal(home[0], [slots[1], slots[3]], r(5)); K = None if arm == 'A' else deal(home[1], [slots[2] + slots[3]], r(6), 8 if arm == 'C' else None)[0]; far = lambda L, j: L[(j + len(L) // 2) % len(L)]
    for j in range(n):
        q, g = divmod(j, 4)
        if g % 2 == 0: k = a[g // 2].next(); own, bown = (0, *I[k][inside[k].next()], 0, k), (0, *B[b.next()], 3, -1)
        else: L = M[g // 2]; own, bown = (1, 2 * L[q], 0, 0, 0, int(home[0][L[q]])), (1, 2 * far(L, q) + 1, 0, 0, 3, -1)
        if arm != 'A' and g > 1: m = 2 * q + g - 2; own, bown = (2, 2 * K[m], 0, 0, 0, int(home[1][K[m]])), (2, 2 * far(K, m) + 1, 0, 0, 3, -1)
        ink.append(own); bare.append(bown)
    return ink, bare
def main(spec, out):
    Q = json.load(open(spec)); U, seed = Q['updates'], Q['seed']; I, B = places(np.load(Q['real']['b'], mmap_mode='r'), json.load(open(Q['real']['names'])) if Q['real'].get('names') else None); home = [np.load(Q[k]['home']) for k in ('moved', 'made')]; assert Q.get('made_up') or all('211' not in str(Q[k]) for k in ('real', 'moved', 'made')) or Q.get('holds_0211'), 'packs of 0211 need holds_0211'; b = json.load(open(Q['base'])); P = np.load(b['plan']); sh = float(Q.get('share', .4)); at = lambda u: int(np.floor(u * 16 * sh / 2 + 1e-9)); NI = np.array([at(u + 1) - at(u) for u in range(U)]); E = np.r_[0, np.cumsum(NI)]; E0 = np.r_[0, np.cumsum(16 - 2 * NI)]; pub = [i for i, d in enumerate(b['pools']) if d['holds_0211'] is False]; old = P[np.isin(P[:, 0], pub)]; old = np.resize(old, (E0[-1], 8))          # a short base begins again; the trainer's own rule (500 updates) looks at that
    r = np.random.default_rng([seed, 1])
    turn = np.concatenate([np.r_[r.permutation(8), r.permutation(8)] for _ in range(U)]); seat = np.concatenate([r.permutation(16) for _ in range(U)]).reshape(U, 16)          # each of the 8 ways twice an update, as the trainer asks
    for arm in Q['arms']:
        k, bare = roll_rows(arm, int(E[-1]), I, B, home, seed); O = np.empty((U, 16, 8), np.int32); pos = {p: 3 + i for i, p in enumerate(pub)}
        for u in range(U):
            row = k[E[u]:E[u + 1]] + bare[E[u]:E[u + 1]] + [(pos[int(q[0])], *q[1:6].tolist()) for q in old[E0[u]:E0[u + 1]]]
            for j, q in enumerate(row): O[u, seat[u, j], :6] = q
        O = O.reshape(-1, 8); O[:, 6], O[:, 7] = turn // 2, turn % 2; f = f'{out}/ARM_{arm}'; os.makedirs(f); np.save(f'{f}/PLAN.npy', O); name = lambda n, q: dict(name=n, v=q['v'], b=q['b'], um=q['um'], roll=q['roll'], holds_0211=bool(Q.get('holds_0211')), even=True, group='stranger', again=0); pools = [name(q, Q[q]) for q in ('real', 'moved', 'made')] + [dict(b['pools'][p], **(dict(again=0) if Q.get('repeat_base') else {})) for p in pub]          # the other rolls keep the trainer's rule: no place twice within 500 updates
        looks = [q for q in b['looks']]; L = []
        for q in looks: z = np.load(q['rows']); assert np.isin(z[:, 0], pub).all(); z = z.copy(); z[:, 0] = [pos[int(p)] for p in z[:, 0]]; g = f'{f}/LOOK_{q["name"]}.npy'; np.save(g, z); L.append(dict(q, rows=g))
        files = {p for q in pools for p in (q['v'], q['b'], q.get('black')) if p} | {f'{f}/PLAN.npy'} | {q['rows'] for q in L}; J = dict(name=f'CURVE_{arm}', made=bool(Q.get('made_up')), rule=Q['rule'], holds_0211=bool(Q.get('holds_0211')), seed=seed, updates=U, pools=pools, plan=f'{f}/PLAN.npy', looks=L, code=md5(os.path.abspath(__file__)), md5={p: b['md5'].get(p) or md5(p) for p in sorted(files)}); json.dump(J, open(f'{f}/LIST.json', 'w'), indent=1)
        c = {n: np.bincount([w // 2 for p, w, *_ in k if p == i], minlength=1) for i, n in ((1, 'moved'), (2, 'made'))}; print(f'arm {arm}: {len(I)} strokes, {len(k)} ink crops: {sum(q[0] == 0 for q in k)} in place, ' + ', '.join(f'{c[n].sum()} {n} ({(c[n] > 0).sum()} different, at most {c[n].max()} times)' for n in c) + f'; LIST {md5(f"{f}/LIST.json")}')
if __name__ == '__main__': main(*sys.argv[1:3])

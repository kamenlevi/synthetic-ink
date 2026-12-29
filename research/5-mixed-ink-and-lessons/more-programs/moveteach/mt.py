"""mt.py (lab moveteach, the test page): does real ink TEACH when it is cut out whole and laid on new papyrus, and does one letter go on teaching when it lies on a new spot every time?
Training only, on half P4A of Paris 4 (kit_P4B), by lab loop's trainer own4.py (imported, md5 fixed, its own arms are never trained here). Start readers PUB 511-513: they never met Paris 4. No scan or label of half P4B is opened, nothing is scored.
A step = the start's 16 public crops (lab loop's stream, read only) + 8 pairs for each arm. A pair has one outline K, cut from a true letter: view 0 is called ink inside K, view 1 bare inside K, everything else is ignored.
  OWN40, OWN160, OWN551   view 0 = the letter at its own place | view 1 = a bare spot, untouched
  M1, M4, M16, M64    view 0 = the same letter, same cut, its ink laid on one of 1, 4, 16, 64 new spots of its own | view 1 = a bare patch laid the same way into the same outline on another new spot, so that neither the paste nor the papyrus round it says anything
  MNEW, MNEW551       the same on a new spot every time
  BOTH                pairs 0-3 as OWN40, pairs 4-7 as MNEW
  TWIN                as MNEW, but the patch laid down is BARE papyrus and is called ink (pairs 0-3 with MNEW's letters and spots, 4-7 with MNEW551's)
  NONE                the untouched and the pasted bare view of the 40-letter pairs, both called bare: the steps without letters
Run B trains NONE once more: byte for byte run A's NONE, or the two runs are not the same training and run B isn't read (none START).
Laying down (lab seen, round 1): all 17 layers as one piece, right way up, full inside the outline, faded out 6 px outside it; the ink is brought to the new window's own scale (median, IQR), as the reader sees it. New spots come from the same windows whose bare spots the arm sees anyway, never from the letter's own place, nor from the place a laid bare patch comes from (the judge 04:58:52, the checker 08:17:51): no arm sees papyrus that its partner doesn't.
"""
import os, sys, json, time, hashlib
LB = 'LABS/'; sys.path.insert(0, f'{LB}/loop0211/code')
import numpy as np, cv2, own4 as O
OWN = 'a8bbc0477030b7283a16dec389e31411'; O.md5f(O.__file__) == OWN or sys.exit('REFUSED: own4.py changed')          # own.py fccf2295 + .clone() + card against processor every 100 steps
NP, N, OFF, G, KIT = O.NP, O.N, O.OFF, O.G, O.KIT; HALF = G // 2; SHIFT = 4000          # SHIFT: my own draws, none of lab loop's
RUNS = dict(A=('NONE', 'OWN40', 'M1', 'MNEW', 'BOTH', 'TWIN', 'OWN551', 'MNEW551'), B=('NONE', 'M4', 'M16', 'M64', 'OWN160')); FADE = 6
KINDS = {'A': {40: ('own', 'bare', 'pasted', 'M1', 'MNEW'), 551: ('own', 'bare', 'pasted', 'MNEW')}, 'B': {40: ('bare', 'pasted', 'M4', 'M16', 'M64'), 160: ('own', 'bare')}}          # crops made for each pair of a set
INK = lambda kind: int(kind not in ('bare', 'pasted'))


def sets(start):
    """the letters of one start: 40 from anywhere in the half (my own draw), 160 that hold these 40, and all 551"""
    n = len(O.letters()['win']); p = np.random.default_rng([896000, int(start)]).permutation(n); return {40: np.sort(p[:40]), 160: np.sort(p[:160]), 551: np.arange(n)}


size = lambda a: 551 if a.endswith('551') else 160 if a.endswith('160') else 40          # letters of an arm


def layout(run):
    """-> {(set, kind): first row}, TWIN's first row, {arm: its 32 rows}. A set's crops lie pair by pair in one block a kind"""
    at, r = {}, 16
    for n, kinds in KINDS[run].items():
        for q in kinds: at[n, q] = r; r += NP
    tw = r if run == 'A' else None; two = lambda a, b, p=range(NP): [v + j for j in p for v in (a, b)]; S = {}
    for a in RUNS[run]:
        n = size(a); k = a.replace(str(n), '')
        S[a] = two(at[n, 'own'], at[n, 'bare']) if k == 'OWN' else two(at[40, 'bare'], at[40, 'pasted']) if a == 'NONE' else two(at[40, 'own'], at[40, 'bare'], range(4)) + two(at[40, 'MNEW'], at[40, 'pasted'], range(4, 8)) if a == 'BOTH' else two(tw, at[40, 'pasted'], range(4)) + two(tw, at[551, 'pasted'], range(4, 8)) if a == 'TWIN' else two(at[n, k], at[n, 'pasted'])
    return at, tw, {a: list(range(16)) + v for a, v in S.items()}, r + (NP if tw else 0)


def paste(host, qh, src, qs, w):
    """src laid on host with weight w: one piece, all layers, in the host window's scale; whole grey levels"""
    z = np.clip((src.astype(np.float32) - qs[0]) / qs[1] * qh[1] + qh[0], 1, 255); return np.clip(np.rint(host + w * (z - host)), 1, 255).astype(np.uint8)


class Mix(O.Mix):
    """batch k depends on the start, the run's arms and k only; the crops of an arm don't depend on which other arms are made"""
    def __init__(s, seed, real, allow, sets_, run=None):
        s.run = run or RUN; s.start = seed; my = sets(seed); super().__init__(SHIFT + seed, real, allow, {str(n): my[n] for n in KINDS[s.run]}); st = json.load(open(f'{KIT}/STORES.json'))['stores']; R = {k: O.rows(f'{KIT}/{k}_0.npy') for k in ('pap', 't')}
        s.V = np.load(f'{KIT}/sv_0.npy', mmap_mode='r'); s.row, s.low, s.q = {}, {}, {}
        for w in sorted(set(sum(s.wins.values(), []))): i = st[w][1]; s.row[w] = i; s.q[w] = s.B[w][0][2]; s.low[w] = cv2.resize(allow(R['t'](i), np.unpackbits(R['pap'](i), axis=-1).astype(bool)).astype(np.float32), (256, 256), interpolation=cv2.INTER_AREA)
        s.lay = layout(s.run); s.K4, s.far, s.used = {}, {}, {}; M = np.load(O.LIST); s.place = dict(zip(M['win'].astype(str), M['place'].astype(str))); s.home = {id(v[0]): w for w, l in s.B.items() for v in l}          # window -> place, bare spot -> window
        s.mark = hashlib.md5((s.mark + s.run + json.dumps(s.lay[2], sort_keys=True)).encode()).hexdigest()

    def draw(s, n, k, j):
        """own.py's pair(), word for word, which also says which letter it is and where the crop lies in the letter's cut"""
        a = str(n); r = np.random.default_rng([895003, s.seed, k, j]); f = lambda v, u: v[min(int(u * len(v)), len(v) - 1)]
        for _ in range(400):
            u = r.random(7); i = int(f(s.sets[a], u[0])); V, K, q = s.L[i]; y, x = int(u[1] * (2 * OFF + 1)), int(u[2] * (2 * OFF + 1)); V, K = V[:, y:y + N, x:x + N], K[y:y + N, x:x + N]; e = [f(s.B[f(s.wins[a], u[3 + 2 * h])], u[4 + 2 * h]) for h in (0, 1)]
            if 250 <= K.sum() <= .5 * N * N and (V[:, K] > 0).mean() > .98 and e[0][0] is not e[1][0] and all((b & K).sum() >= .9 * K.sum() for _, b, _ in e): return i, y, x, K, (V, K, q), e
        raise AssertionError(f'{a}: no pair at step {k}')

    def weight(s, i, y, x):
        """1 inside the letter's outline, 0 from 6 px outside it on, for the crop at (y, x) of its cut"""
        if i not in s.far: s.far[i] = np.minimum(np.rint(cv2.distanceTransform((~s.L[i][1]).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE) * 40), 255).astype(np.uint8)
        return np.interp(s.far[i][y:y + N, x:x + N] / 40., (0, FADE), (1, 0)).astype(np.float32)

    def spot(s, n, i, c, lay=None):
        """new spot number c of letter i: window and the middle of the letter's cut there. The whole cut has at least 95 % bare papyrus under the outline (and 6 px round it), at another place than the letter's own and, if a bare patch is laid, than the place of its window 'lay'"""
        if i not in s.K4: d = cv2.dilate(s.L[i][1].astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))); s.K4[i] = cv2.resize(d.astype(np.float32), (G // 4, G // 4), interpolation=cv2.INTER_AREA)
        r = np.random.default_rng([896100, s.seed, n, i, c]); W = [w for w in s.wins[str(n)] if s.place[w] not in (s.place[s.win[i]], s.place.get(lay))]; d = s.K4[i]
        for _ in range(200):
            w = W[int(r.integers(len(W)))]; m = np.flatnonzero(cv2.matchTemplate(s.low[w], d, cv2.TM_CCORR).ravel() >= .95 * d.sum())
            if len(m): a, b = divmod(int(m[int(r.integers(len(m)))]), 256 - G // 4 + 1); return w, 4 * a + HALF, 4 * b + HALF
        raise AssertionError(f'no spot for letter {i}')

    def host(s, n, i, c, y, x, lay=None):
        """the papyrus under crop (y, x) of letter i's cut on its new spot number c; a spot with a black px in the cut is passed over"""
        for t in range(50):
            w, a, b = s.spot(n, i, c + 100000000 * t, lay); V = np.asarray(s.V[s.row[w], :, a - HALF:a + HALF, b - HALF:b + HALF])
            if (V > 0).all(): return V[:, y:y + N, x:x + N], s.q[w], (w, a, b)
        raise AssertionError(f'no whole spot for letter {i}')

    def patch(s, n, k, j, K, not_, on):
        """a third bare spot, bare under the outline and without black px, not from the place of window 'on' where it is laid; TWIN calls its papyrus ink"""
        r = np.random.default_rng([896102, s.seed, n, k, j]); W = [w for w in s.wins[str(n)] if s.place[w] != s.place[on]]
        for _ in range(2000):
            v = s.B[W[int(r.integers(len(W)))]]; V, b, q = v[int(r.integers(len(v)))]
            if all(V is not z for z in not_) and (b & K).sum() >= .9 * K.sum() and (V > 0).all(): return V, b, q
        raise AssertionError('no patch')

    def views(s, n, k, j):
        """-> {kind: (crop, scale, labelled px)}, outline, px without black in letter and bare views (black in all views where one of the three is black)"""
        s.used = {}; i, y, x, K, own, e = s.draw(n, k, j); w = s.weight(i, y, x); u = np.random.default_rng([896101, s.seed, n, k, j]).random(); (E0, b0, q0), (E1, b1, q1) = e; o = {}
        for kind in KINDS[s.run][n]:
            if kind == 'own': o[kind] = (own[0], own[2], K)
            elif kind == 'bare': o[kind] = (E0, q0, K & b0)
            elif kind == 'pasted': lay = s.home[id(E1)]; H, qh, sp = s.host(n, i, 20000000 + NP * k + j, y, x, lay); s.used[kind] = (lay, sp[0]); o[kind] = (paste(H, qh, E1, q1, w), qh, K & b1)
            else: H, qh, sp = s.host(n, i, 10000 + NP * k + j if kind == 'MNEW' else int(u * int(kind[1:])), y, x); s.used[kind] = (s.win[i], sp[0]); o[kind] = (paste(H, qh, own[0], own[2], w), qh, K)
        if s.run == 'A' and (j < 4) == (n == 40): H, qh, sp = s.host(n, i, 10000 + NP * k + j, y, x); V, b, q = s.patch(n, k, j, K, (E0, E1), sp[0]); s.used['TWIN'] = (s.home[id(V)], sp[0]); o['TWIN'] = (paste(H, qh, V, q, w), qh, K & b)
        return o, K, (own[0] > 0) & (E0 > 0) & (E1 > 0)

    def at(s, k):
        XR, Y = s.real.at(k); at, tw, _, rows = s.lay; X, L = np.empty((rows, 17, N, N), np.float32), np.full((rows, N, N), 255, np.uint8); X[:16], L[:16] = XR, Y; z = np.linspace(-1, 1, 17, dtype=np.float32)[:, None, None]
        for n in KINDS[s.run]:
            for j in range(NP):
                o, K, seen = s.views(n, k, j); g = np.random.default_rng([895004, s.seed, k, j]); d = g.standard_normal(3) * .1; turn, flip = int(g.integers(4)), g.random() < .5
                for kind, (V, q, ok) in o.items():
                    V = np.where(seen, V, 0); x = (V.astype(np.float32) - q[0]) / q[1] * np.float32(np.exp(d[0])) + np.float32(d[1]) + np.float32(d[2]) * z; l = np.full((N, N), 255, np.uint8); l[ok & (V > 0).all(0)] = INK(kind); x, l = np.rot90(x, turn, axes=(1, 2)), np.rot90(l, turn); r = (tw if kind == 'TWIN' else at[n, kind]) + j; X[r], L[r] = (x[..., ::-1], l[..., ::-1]) if flip else (x, l)
        return X, L


RUN = 'A'
KEEP, CKPT = (850, 900, 950), 'DISK/LAB_MOVETEACH_ckpt'          # with the filed weights of step 1000 the last four states (the lead, 22 Dec 08:01:49)


def train(run, seed, K, DEV, out, minutes, d):
    """own4.py's train(), unchanged, with my arms, rows and crops put in; the record carries this file's md5. Beside it the weights after steps 850, 900 and 950 are copied to T9: own.py's own progress line, printed after such a step, sets it off; nothing is computed"""
    global RUN
    RUN = run; my = sets(seed); O.ARMS = RUNS[run]; O.SLOT = layout(run)[2]; O.Mix = Mix; O.__file__ = os.path.abspath(__file__); O.picks = lambda E: {int(seed): {a: my[size(a)] for a in RUNS[run]}}; import r0211 as Z; make, nets = Z.Q.reader, []

    def reader(*a):          # the first readers made are the arms, in order; own4.py makes one more at every comparison with the processor
        n = make(*a); len(nets) < len(RUNS[run]) and nets.append(n); return n

    def line(*a, **k):
        print(*a, **k)
        if int(K) == 1000 and len(a) == 3 and a[1] in KEEP and str(a[2]).endswith('s a step'):
            try: keep(run, seed, a[1], nets)
            except OSError as e: print('CHECKPOINT NOT KEPT', a[1], e, flush=True)
    Z.Q.reader, O.print = reader, line; O.train(seed, K, DEV, out, minutes, d)


def keep(run, seed, k, nets):
    import torch; os.makedirs(CKPT, exist_ok=True); assert len(nets) == len(RUNS[run])
    for a, n in zip(RUNS[run], nets): torch.save({q: v.detach().cpu().clone() for q, v in n.state_dict().items()}, f'{CKPT}/{run}_{a}_p{seed}_{k:04d}.pt')


def none(d, seed):
    """run A and run B both train NONE: the same crops, the same weights?"""
    A, B = (json.load(open(f'{d}/{r}/NONE_p{seed}.json')) for r in 'AB'); ok = A['weights'] == B['weights'] and A['K'] == B['K'] and A['code'] == B['code']; print(f'NONE {seed}: run A {A["weights"][:8]}, run B {B["weights"][:8]}', 'THE SAME TRAINING' if ok else 'DIFFERENT: RUN B IS NOT READ'); sys.exit(0 if ok else 1)


def auc_place(Y):
    """lab ink0211's (r0211b.py eeda4b96), word for word: labels (crops, 128, 128) -> how well a fixed map of the place, learned on half of the pairs, ranks ink above bare on the others (no papyrus seen)"""
    P = np.arange(len(Y)) // 2 % 2; ink, bl = [np.stack([(Y[P == h] == v).sum(0) for h in (0, 1)]).astype(np.float32) for v in (1, 0)]; G_ = lambda a: cv2.GaussianBlur(a, (0, 0), 3.); o = []
    for h in (0, 1):
        i, b = G_(ink[h] / ink[h].sum()), G_(bl[h] / bl[h].sum()); q = np.argsort((i / (i + b + 1e-9)).ravel(), kind='stable'); I, B_ = ink[1 - h].ravel()[q], bl[1 - h].ravel()[q]; o.append(float((I * (np.cumsum(B_) - B_ / 2)).sum() / I.sum() / B_.sum()))
    return sum(o) / 2


def place(n, d):
    """can ink be guessed from the place in the crop alone? Labels only; bar .55 (lab history: .73 to .84 in older trainings)"""
    n = int(n); m = Mix(511, O.Nothing(), O.bare_rule(), None, 'A'); R = O.Stream(d, 511); YR = np.concatenate([R.at(k)[1] for k in range(n)]); print(f'public crops alone {auc_place(YR):.3f}')
    for q in (40, 551):
        Y = []
        for k in range(n):
            for j in range(NP):
                i, y, x, K, own, e = m.draw(q, k, j); g = np.random.default_rng([895004, m.seed, k, j]); g.standard_normal(3); t, f = int(g.integers(4)), g.random() < .5
                for v, ok in ((1, K), (0, K & e[1][1])): l = np.full((N, N), 255, np.uint8); l[ok] = v; l = np.rot90(l, t); Y.append(l[..., ::-1] if f else l)
        Y = np.stack(Y); a = auc_place(Y); print(f'pairs of the {q} letters alone {a:.3f} {"PASS" if abs(a - .5) < .05 else "FAIL"} | with the public crops, as trained {auc_place(np.concatenate([YR, Y])):.3f}', flush=True)


def speed(n):
    """how long one batch takes on one core, without the public crops"""
    m = Mix(511, O.Nothing(), O.bare_rule(), None, 'A'); m.at(0); t = time.time(); [m.at(k) for k in range(1, int(n) + 1)]; print(f'{(time.time() - t) / int(n):.2f} s a batch, peak MB', O.small(99999))


STEPS_ = 40


def test(part):
    """geo: how the ink is laid down | rows: which crop and label goes to which arm. Two parts that don't need each other"""
    ok = []; say = lambda t, c: (ok.append(bool(c)), print('PASS' if c else 'FAIL', t, flush=True)); end = lambda: (print(f'{part}: {sum(ok)} of {len(ok)} PASS, peak MB', O.small(99999)), sys.exit(0 if all(ok) else 1)); m = Mix(511, O.Nothing(), O.bare_rule(), None, 'A'); at, tw, S, rows = m.lay
    if part == 'rows': return rows_test(m, say, end)
    say('40 different letters a start, inside the 160, inside the 551', all(len(set(z[40].tolist())) == 40 and set(z[40].tolist()) <= set(z[160].tolist()) and len(set(z[160].tolist())) == 160 for z in map(sets, O.STARTS))); same = []
    for k in range(6):
        for n in (40, 551): i, y, x, K, own, e = m.draw(n, k, 1); K2, own2, e2 = O.Mix.pair(m, str(n), k, 1); same.append((K == K2).all() and (own[0] == own2[0]).all() and all(p[0] is q[0] for p, q in zip(e, e2)) and (m.L[i][1][y:y + N, x:x + N] == K).all())
    say("my draw is own.py's pair()", all(same)); C = []; I = []; spots = {}; big = 0
    for k in range(10):
        for n in (40, 551):
            for j in range(NP):
                i, y, x, K, own, e = m.draw(n, k, j); w = m.weight(i, y, x); o, _, seen = m.views(n, k, j); H, qh, sp = m.host(n, i, 10000 + NP * k + j, y, x); V = o['MNEW'][0]; lay = m.home[id(e[1][0])]; far = w == 0; z = (own[0].astype(np.float32) - own[2][0]) / own[2][1]; p = (V.astype(np.float32) - qh[0]) / qh[1]; free = (K & seen.all(0))[None] & (V > 1) & (V < 255) & (own[0] > 0)
                C.append(((V[:, far] == H[:, far]).all(), float(np.abs(p - z)[free].max() * qh[1]) <= .51, all(m.place[a_] != m.place[h_] for a_, h_ in m.used.values()) and set(m.used) >= {'pasted', 'MNEW'}, (o['pasted'][0][:, far] == m.host(n, i, 20000000 + NP * k + j, y, x, lay)[0][:, far]).all(), (w[K] == 1).all(), 'TWIN' not in o or (o['TWIN'][0][:, far] == V[:, far]).all() and (o['TWIN'][0][:, K] != V[:, K]).any())); low = np.asarray(m.low[sp[0]]); a, b_ = sp[1] // 4 - G // 8, sp[2] // 4 - G // 8; I.append(float((low[a:a + G // 4, b_:b_ + G // 4] * m.K4[i]).sum() / m.K4[i].sum())); spots.setdefault((n, i), set()).add(sp)
    C = np.array(C); [say(t, C[:, q].all()) for q, t in enumerate(('6 px outside the outline the new papyrus is untouched', "inside the outline lies the letter's own px, layer by layer, to half a grey level", 'neither a letter nor a laid bare patch lies at its own place', 'the pasted bare view lies on another new spot, untouched 6 px outside the outline', 'full weight inside the outline', 'TWIN lies on the same spot in the same outline with other papyrus'))]; say(f'every new spot is at least 95 % bare under the outline (least {min(I):.3f})', min(I) >= .95)
    c = {q: len({m.spot(40, int(sets(511)[40][0]), v) for v in range(q)}) for q in (4, 16, 64)}; say(f'4, 16 and 64 spots of one letter are different places {c}', all(q == v for q, v in c.items())); T = [(m.views(n, k, j), dict(m.used))[1] for k in range(100, 100 + STEPS_) for n in (40, 551) for j in range(NP)]; P = [m.place[a_] == m.place[h_] for t in T for a_, h_ in t.values()]; say(f'{len(P)} more pieces laid down, {sum(P)} at their own place', len(P) > 40 * STEPS_ and not any(P)); end()


def rows_test(m, say, end):
    at, tw, S, rows = m.lay; b = Mix(511, O.Nothing(), O.bare_rule(), None, 'B'); X, L = m.at(3); X2, L2 = b.at(3); atb = b.lay[0]
    say('run B shows the same bare views as run A, byte for byte', (X[at[40, 'pasted']:at[40, 'pasted'] + NP] == X2[atb[40, 'pasted']:atb[40, 'pasted'] + NP]).all() and (L[at[40, 'pasted']:at[40, 'pasted'] + NP] == L2[atb[40, 'pasted']:atb[40, 'pasted'] + NP]).all()); say('all px finite', np.isfinite(X).all() and np.isfinite(X2).all()); again = O.From(m, 2).at(1); say('a batch is the same when training goes on after a pause', (again[0] == X).all() and (again[1] == L).all())
    say('NONE has the same 32 rows in both runs, whole slices of 8 in the same order', (X[S['NONE']] == X2[b.lay[2]['NONE']]).all() and (L[S['NONE']] == L2[b.lay[2]['NONE']]).all() and all(v % 8 == 0 for q in (at, atb) for v in q.values()))
    for a, r, L_ in [(a, r, L) for a, r in S.items()] + [(a, r, L2) for a, r in b.lay[2].items()]:
        l = L_[r[16:]]; i, z = l[::2], l[1::2]; say(f'{a}: 32 rows, view 0 says {"bare" if a == "NONE" else "ink"} only, view 1 bare only', len(r) == 32 and set(np.unique(i)) <= {0 if a == 'NONE' else 1, 255} and set(np.unique(z)) <= {0, 255} and (i != 255).any((1, 2)).all() and (z != 255).any((1, 2)).all())
    say('OWN40, M1 and MNEW label the same ink px', all((L[S['OWN40'][16::2]] == L[S[a][16::2]]).all() for a in ('M1', 'MNEW'))); cnt = [np.mean([(L[S[a][16 + v::2]] != 255).sum((1, 2)).mean()]) for a in ('MNEW', 'MNEW551') for v in (0, 1)]; say(f'ink and bare views label about the same number of px {np.round(cnt).tolist()}', all(abs(cnt[2 * q] / cnt[2 * q + 1] - 1) < .06 for q in (0, 1)))
    end()


if __name__ == '__main__':
    c = sys.argv[1]
    if c == 'test': test(sys.argv[2])
    elif c == 'speed': speed(sys.argv[2])
    elif c == 'place': place(*sys.argv[2:4])
    elif c == 'train': train(*sys.argv[2:9])
    elif c == 'none': none(*sys.argv[2:4])
    else: sys.exit('test geo|rows | speed N | place N DIR | train RUN START K DEV OUT MINUTES DIR | none DIR START')

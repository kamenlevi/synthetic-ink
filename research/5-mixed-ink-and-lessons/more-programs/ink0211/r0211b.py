"""lab ink0211 r0211b.py: version 2 of the 0211 reader's training: REAL 0139 ink moved whole onto new papyrus instead of an average look. RECIPE_0211.md, step 3. Opens no scored letter, no 0211 px; makes no map.
Why: real ink laid on any bare papyrus is seen in full by readers of real ink, paint made from averages isn't (lab seen 02:57, the checker checked, on Paris 4). Not shown: that it teaches.
Start, loss, optimiser, schedule, 16 real crops a step, hosts, 0211-like papyrus: r0211.py's, unchanged (imported). New: the 8 pairs.
A pair = one bare crop of 0139 (training windows of cell 0B) and one outline, taken with its ink from a window crop round one of lab fine's 242 clear 0139 letters (same training windows; the crop's middle moves by up to 56 px, so the letter lies anywhere; real letters are ~300 px tall, so most crops hold a part). View 0: the real ink is moved in. View 1: a BARE patch from another spot is moved in, in the same outline. So pasting itself teaches nothing. Ink never lands in the window it came from.
Labels: inside the outline 1 (view 0) or 0 (view 1); everything outside is ignored, so neither the place nor 'inside a moved patch' says ink (the judge's the test rules; command place). Bare papyrus outside is taught by the 16 real crops.
Moving a patch: the pair may be turned by 0 or 180 degrees or mirrored only (the fibres keep their direction), never up or down: every layer stays the layer it was, each layer shifted to the grey of the host's ring (6-16 px round the outline); full inside, fading to 0 at 6 px outside. Contrast is left as it is. Sheets: the host's lies at layer 5-8, as 0211's does; donors' and bare donors' at 4-9. WHY NO SHIFT (ownsite2.py, 04:14): 0139's ink lies round layer 6 whether the bright sheet beside it lies at 2-4 (peak at layers 6-7) or at 9-11 (peak at 4-5). Lining the sheets up, as the versions before did, spread the ink over layers 0-5.
Arms (same crops, outlines, places, draws): REAL = real ink, papyrus as it is | REAL_H = the finished REAL crop made like 0211's (hostx, setting C) | DARK_H = REAL_H with every second pair's brightness turned round | PAINT_H = r0211.py's paint (0139's look and Paris 4's, half and half) in the same outlines on 0211-like papyrus, laid on a moved bare patch so that every view of every arm has the same seams; its view 1 is REAL_H's | NONE_H = 0211-like papyrus, view 1 twice, from two different bare spots.
  OWN_H = NO CUTTING AT ALL: view 0 is the letter at its own place, its whole crop made 0211-like; view 1 the bare host, made 0211-like, nothing moved in. Inside the outline 1 / 0; the letter's own bare papyrus 8-16 px outside is 0 (no seam there). Asked for by lab scale-NET's warning (04:01: letters cut along their outline spoil a made-up reader): if REAL_H fails and OWN_H doesn't, the cutting is to blame.
  r0211b.py build N OUT.npz | same (a subset of arms gives the same crops, byte for byte) | train START K DEV OUT   (ARMS=REAL_H,NONE_H in the environment: only these) | place N (what the place alone gives, labels only) | depth N (ink minus twin, layer by layer)"""
import os, sys, json, math, time, hashlib
H = 'LABS/ink0211'; sys.path.insert(0, f'{H}/code')
import r0211 as Z, numpy as np, cv2; S, Q, F, NP = Z.S, Z.Q, Z.F, Z.NP; ARMS = ('REAL', 'REAL_H', 'DARK_H', 'PAINT_H', 'NONE_H', 'OWN_H'); B0 = f'{S.LB}/fine/big'; R0211 = 'acd1d67456f4b5ee89e7f194de58513e'; assert S.md5f(Z.__file__) == R0211
if os.environ.get('ARMS'): ARMS = tuple(a for a in ARMS if a in os.environ['ARMS'].split(',')); assert len(ARMS) == len(os.environ['ARMS'].split(','))          # some arms only: same draws, same crops, less work
SLOT = {a: list(range(16)) + list(range(16 + 16 * i, 32 + 16 * i)) for i, a in enumerate(ARMS)}; OFF, RING = 56, False          # the letter lies anywhere in the crop; no 'bare' label round it: the place must not give the ink away (the judge the test rules, measured by 'place')
def prof(V, q): return V[:, q].astype(np.float32).mean(1)
def top(p):                                                         # the sheet's layer from a smoothed layer profile
    s = p.copy(); s[1:-1] = .25 * p[:-2] + .5 * p[1:-1] + .25 * p[2:]; return int(s[2:12].argmax()) + 2
def move(host, K, src, ks, ring_s):
    """src (17, 128, 128) with outline ks and its bare ring ring_s; K = the same outline at its new place in host. -> host with the patch"""
    (y, x), (a, b) = (np.argwhere(m).min(0) for m in (K, ks)); sd = cv2.distanceTransform((~K).astype(np.uint8), cv2.DIST_L2, 5); w = np.interp(sd, (0, 6), (1, 0)).astype(np.float32); r = (sd > 6) & (sd <= 16) & (host > 0).all(0)
    ph, ps = prof(host, r), prof(src, ring_s); T = np.float32([[1, 0, x - b], [0, 1, y - a]]); m = np.stack([cv2.warpAffine(src[l].astype(np.float32), T, (128, 128), flags=cv2.INTER_NEAREST, borderValue=-999.) for l in range(17)])
    ok = (m > 0).all(0) & (host > 0).all(0); m += (ph - ps)[:, None, None]; return np.where(ok, np.clip(np.rint(host + w * (m - host)), 1, 255), host).astype(np.uint8)
class Mix(Z.Mix):
    def __init__(s, seed, px, D, TU, real):
        super().__init__(seed, px, D, TU, real); M = np.load(f'{B0}/FM_clearS.npz'); w = M['win'].astype(str); C = json.load(open(f'{F}/data/proxy4/SPLIT3.json'))['cells']['0B']; at = {n: i for i, n in enumerate(real.w)}; s.c = []
        for i in np.flatnonzero(M['scroll'].astype(str) == 'PHerc0139'): assert w[i] in C['train'] and w[i] not in C['test'] and w[i] in at; s.c.append((at[w[i]], *(int(v) for v in M['yx'][i, 0])))
        assert len(s.c) == 242
    def crop(s, i, y, x, n): return np.array(s.real.v[i][:, y:y + n, x:x + n]), s.real.lab[i][y:y + n, x:x + n]
    def letter(s, r, n):
        """-> crop, outline, its bare ring"""
        for _ in range(100):
            i, y, x = s.c[r.integers(len(s.c))]; y, x = (int(np.clip(v - n // 2 + r.integers(-OFF, OFF + 1), 0, s.px.HW - n)) for v in (y, x)); V, lab = s.crop(i, y, x, n); K = lab == 1; sd = cv2.distanceTransform((~K).astype(np.uint8), cv2.DIST_L2, 5); q = (sd > 6) & (sd <= 16) & (lab == 0) & (V > 0).all(0)
            if 250 <= K.sum() <= .5 * n * n and q.sum() >= 300 and (V[:, K] > 0).mean() > .98 and 4 <= top(prof(V, q)) <= 9: f = int(r.integers(4)); c = lambda a: np.ascontiguousarray(a[..., ::-1, :] if f == 1 else a[..., ::-1] if f == 2 else a[..., ::-1, ::-1] if f == 3 else a); return c(V), c(K), c(q), i
        raise AssertionError('no letter')
    def bare(s, r, K, sd, n, away, host=False):
        """a bare crop with room for the outline, never from window away (the donor letter's): crop, its ring, window, the teacher's bare px"""
        for _ in range(3000):
            i, y, x = (int(q) for q in s.h[r.integers(len(s.h))]); V, lab = s.crop(i, y, x, n); q = (sd > 6) & (sd <= 16) & (lab == 0) & (V > 0).all(0)
            if i != away and (lab[sd <= 10] == 0).mean() > .98 and q.sum() >= 300 and 4 <= top(prof(V, q)) <= 9 and (not host or 5 <= top(prof(V, q)) <= 8 and abs(top(prof(V, q)) + .5 - s.hs[s.real.w[i]][0]) <= 1): return V, q, i, lab == 0          # a host's sheet lies where 0211's does (layer 6-7 in 108 of 109 windows) and where hostx squeezes
        return None
    def pair2(s, k, j):
        r = np.random.default_rng([930400, s.seed, k, j]); n = s.px.TR
        for _ in range(50):
            V, K, q, w = s.letter(r, n); sd = cv2.distanceTransform((~K).astype(np.uint8), cv2.DIST_L2, 5); b = [s.bare(r, K, sd, n, w, h) for h in (True, False, False)]
            if all(b): (B, _, i, blank), e1, e2 = b; return B, blank, K, sd, (V, K, q), (e1[0], K, e1[1]), (e2[0], K, e2[1]), i, r, w
        raise AssertionError('no pair found')
    def at(s, k):
        XR, Y = s.real.at(k); n = s.px.TR; z = np.linspace(-1, 1, s.px.NL, dtype=np.float32)[:, None, None]; O = {a: (np.empty((2 * NP, 17, n, n), np.float32), np.full((2 * NP, n, n), 255, np.uint8)) for a in ARMS}; pad = ((0, 0), (48, 48), (48, 48))
        for j in range(NP):
            B, blank, K, sd, P, E1, E2, i, r, dw = s.pair2(k, j); g, o, tl = r.standard_normal(3) * .1; q, f = int(r.integers(4)), r.random() < .5; seed = int(r.integers(2 ** 31)); st = s.real.st[i]; a, b = s.hs[s.real.w[i]][1:]; tu = lambda V, u=i: Z.turned(np.pad(V, pad, 'reflect'), s.hs[s.real.w[u]][0])[:, 48:-48, 48:-48]
            I, e, e2 = move(B, K, *P), move(B, K, *E1), move(B, K, *E2); on = lambda *q: any(a_ in ARMS for a_ in q); H1, t2 = tu(e), (a, b); IH = tu(I) if on('REAL_H', 'DARK_H') else None; H2 = tu(e2) if on('PAINT_H', 'NONE_H') else None; PH = np.where(H2 > 0, np.clip(H2.astype(np.int16) + S.paint(K, e2, seed, 'S' if j < NP // 2 else 'P4') - e2, 1, 255), 0).astype(np.uint8) if on('PAINT_H') else None
            W5 = dict(REAL=(I, e, st), REAL_H=(IH, H1, t2), DARK_H=(Z.dark(IH, H1) if j % 2 and on('DARK_H') else IH, H1, t2), PAINT_H=(PH, H1, t2), NONE_H=(H2, H1, t2), OWN_H=(tu(P[0], dw), tu(B), None) if on('OWN_H') else None); lab = np.full((n, n), 255, np.uint8); lab[(sd > 10) & (sd <= 30) & (B > 0).all(0) & blank & RING] = 0
            for nm in ARMS:
                v0, v1, t = W5[nm]; own = nm == 'OWN_H'
                for v, V in enumerate((v0, v1)):
                    t = (tuple(s.hs[s.real.w[dw]][1:]) if v == 0 else t2) if own else t; V = (V.astype(np.float32) - t[0]) / t[1] * np.float32(np.exp(g)) + np.float32(o) + np.float32(tl) * z; l = lab.copy(); l[K] = int(v == 0 and nm != 'NONE_H'); l[P[2] & (sd > 8) & (own and v == 0)] = 0; V, l = np.rot90(V, q, axes=(1, 2)), np.rot90(l, q); O[nm][0][2 * j + v], O[nm][1][2 * j + v] = (V[..., ::-1], l[..., ::-1]) if f else (V, l.copy())
        return np.concatenate([XR] + [O[a][0] for a in ARMS]), np.concatenate([Y] + [O[a][1] for a in ARMS])
def build(n, out):
    R2, px, a2, torch, D, TU, real = Z.world(511); m = Mix(511, px, D, TU, real); r = np.random.default_rng(1); V, k, q, _ = m.letter(r, 128); B = np.clip(np.rint(r.normal(70, 5, (17, 128, 128)) + 60 * np.exp(-.5 * ((np.arange(17) - 6) / 2.) ** 2)[:, None, None]), 1, 255).astype(np.uint8); s0 = move(B, k, V, k, q)
    e = [np.ptp((s0[l].astype(int) - V[l])[k & (s0[l] > 1) & (s0[l] < 255) & (V > 0).all(0)]) for l in range(17)]; print('letters in the store', len(m.c), '| moved letter against the original: one grey shift a layer, largest leftover', max(e)); assert max(e) <= 1
    t0 = time.time(); T = [m.at(i) for i in range(int(n))]; print(f'{(time.time() - t0) / int(n):.1f} s a batch'); XX, YY = np.stack([t[0] for t in T]), np.stack([t[1] for t in T]); np.savez(out, x=XX[:, 16:].astype(np.float16), y=YY[:, 16:]); hp = lambda x: np.stack([l - cv2.GaussianBlur(l, (0, 0), 2.) for l in x])
    for nm in ARMS:
        x, ref = XX[:, SLOT[nm][16:]], YY[:, SLOT['REAL'][16:]]; d, e, u = [], [], []
        for b in range(len(x)):
            for i in range(0, 16, 2):
                kk = ref[b, i] == 1; sd = cv2.distanceTransform((~kk).astype(np.uint8), cv2.DIST_L2, 5); out_ = (sd > 10) & (sd <= 30); c = [x[b, i + v][:, kk].mean(1) - x[b, i + v][:, out_].mean(1) for v in (0, 1)]; h_ = [hp(x[b, i + v]) for v in (0, 1)]; d.append(c[0] - c[1]); u.append(c[1]); e.append(np.log(h_[0][:, kk].std(1) / h_[1][:, kk].std(1)))
        d, e, u = map(np.array, (d, e, u)); se = lambda v: float(v.std() / len(v) ** .5); print(f'{nm:8s} ink view minus bare view inside the outline, by layer, IQRs', d.mean(0).round(2).tolist(), f'| layers 5-7 {d[:, 5:8].mean():+.3f} +- {se(d[:, 5:8].mean(1)):.3f} | fine detail at 8-12, log ratio {e[:, 8:13].mean():+.3f} +- {se(e[:, 8:13].mean(1)):.3f} | bare patch minus its surroundings {u[:, 5:8].mean():+.3f} +- {se(u[:, 5:8].mean(1)):.3f}')
    assert (YY[:, SLOT['NONE_H'][16:]] != 1).all() and np.isfinite(XX).all(); assert all((YY[:, SLOT[a][16:]] == YY[:, SLOT['REAL'][16:]]).all() for a in ('REAL_H', 'DARK_H', 'PAINT_H')); print('ink px a crop, median', int(np.median([(y == 1).sum() for y in YY[:, 16:32][:, ::2].reshape(-1, 128, 128)])), '| BUILD OK')
def auc_place(Y, w=None):
    """labels (crops, 128, 128) -> how well a fixed map of the place, learned on the even crops' pairs, ranks ink above bare on the others (no papyrus seen)"""
    P = np.arange(len(Y)) // 2 % 2; ink, bl = [np.stack([(Y[P == h] == v).sum(0) for h in (0, 1)]).astype(np.float32) for v in (1, 0)]; G = lambda a: cv2.GaussianBlur(a, (0, 0), 3.); o = []
    for h in (0, 1):
        i, b = G(ink[h] / ink[h].sum()), G(bl[h] / bl[h].sum()); q = np.argsort((i / (i + b + 1e-9)).ravel(), kind='stable'); I, B_ = ink[1 - h].ravel()[q], bl[1 - h].ravel()[q]; o.append(float((I * (np.cumsum(B_) - B_ / 2)).sum() / I.sum() / B_.sum()))
    return sum(o) / 2
def place(n):
    global OFF, RING
    R2, px, a2, torch, D, TU, real = Z.world(511); m = Mix(511, px, D, TU, real); n = int(n); YR = np.concatenate([np.asarray(real.at(k)[1]) for k in range(n)]); print(f'real crops alone {auc_place(YR):.3f} ({len(YR)} crops)')
    for off, ring in ((56, False), (56, 'own')):
        OFF, RING = off, ring; Y = []
        for k in range(n):
            for j in range(NP):
                r = np.random.default_rng([930400, 511, k, j]); V, K, q, w = m.letter(r, 128); sd = cv2.distanceTransform((~K).astype(np.uint8), cv2.DIST_L2, 5); f = int(r.integers(4))
                for v in (1, 0): l = np.full((128, 128), 255, np.uint8); l[q & (sd > 8) & (RING == 'own' and v == 1)] = 0; l[K] = v; Y.append(np.rot90(l, f))
        Y = np.stack(Y); print(f'letter within {off} px of the middle, {'OWN_H, own ring labelled' if ring else 'moved ink, no ring labelled'}: pairs alone {auc_place(Y):.3f} | with the real crops, as trained {auc_place(np.concatenate([YR, Y])):.3f}', flush=True)
def depth(n):
    """ink view minus twin inside the outline (each against its own 6-16 px surroundings), layer by layer, over many pairs; NONE_H = two bare patches"""
    R2, px, a2, torch, D, TU, real = Z.world(511); m = Mix(511, px, D, TU, real); O = {a: [] for a in ARMS}
    for k in range(int(n)):
        X, Y = m.at(k)
        for a in ARMS:
            x, y = X[SLOT[a][16:]], Y[SLOT[ARMS[0]][16:]]
            for i in range(0, 16, 2): O[a].append((x[i] - x[i + 1])[:, y[i] == 1].mean(1))
    for a in ARMS: v = np.array(O[a]); print(f'{a:7s} {len(v)} pairs | ink view minus twin by layer, IQRs', [round(float(q), 3) for q in v.mean(0)], '| +-', [round(float(q), 3) for q in v.std(0) / len(v) ** .5], flush=True)
def same():
    global ARMS, SLOT
    R2, px, a2, torch, D, TU, real = Z.world(511); m = Mix(511, px, D, TU, real); X, Y = m.at(3); full = {a: SLOT[a] for a in ARMS}; ARMS = ('REAL_H', 'NONE_H', 'OWN_H'); t0 = time.time(); X2, Y2 = m.at(3); t1 = time.time() - t0
    for i, a in enumerate(ARMS): q = list(range(16)) + list(range(16 + 16 * i, 32 + 16 * i)); assert (X[full[a]] == X2[q]).all() and (Y[full[a]] == Y2[q]).all(), a
    print(f'SUBSET OK: REAL_H, NONE_H and OWN_H alone get the same crops and labels, byte for byte; {t1:.1f} s a batch')
def train(seed, K, DEV, out):
    Z.ARMS, Z.SLOT, Z.Mix = ARMS, SLOT, Mix; src = Z.train.__code__.co_consts; assert 'BOTH' in src; import inspect
    c = inspect.getsource(Z.train); assert c.count("N['BOTH']") == 1 and c.count('os.path.abspath(__file__)') == 1; c = c.replace("N['BOTH']", "N[ARMS[0]]").replace('os.path.abspath(__file__)', repr(os.path.abspath(__file__))); G = dict(vars(Z)); exec(c, G); G['train'](seed, K, DEV, out)
if __name__ == '__main__': {'build': build, 'same': same, 'place': place, 'depth': depth, 'train': train}[sys.argv[1]](*sys.argv[2:])

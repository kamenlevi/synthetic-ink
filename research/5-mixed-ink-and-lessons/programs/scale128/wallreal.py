"""wallreal.py (lab scale128): the test page version 2. Is the 4x wall in the reader or in the paint, and does a library of unique letters help on REAL ink? Trained readers are only read; nothing is trained; CPU, one thread.

       wallreal.py paint                part P: picks the strength, then all 15 readers on painted and unpainted patches -> out/WALL_*.npz
       wallreal.py real EXT_YES_FILE    part R + the far bare patches: refuses without the judge's yes on file
       wallreal.py read P | PRL         prints the filed lines
A map is kept as 32 x 32 cells of 4 px (mean of the raw output) next to the patch's score, so memory stays small."""
import os
for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ[v] = '1'
import sys, json, time, hashlib, zipfile, resource, types
import numpy as np, cv2, torch
cv2.setNumThreads(1); torch.set_num_threads(1); T0 = time.time()
LB = 'LABS/'; FA = 'LABS/first_painters/'; ME = f'{LB}/scale128'; OUT = f'{ME}/out'; N, L, CELL, G = 128, 17, 4, 32
ARMS = dict(PUB=('mix-0b-{a}', 'MB'), DVA1=('r3-dva1-{s}', 'DVA1'), DVA4=('r3-dva4-{s}', 'DVA4'), DVA8=('r3-dva8-{s}', 'DVA8'), AR=('r2-ar-{s}', 'R2AR')); SEEDS = (511, 512, 513); PAINTED = ('PUB', 'DVA1', 'DVA4', 'DVA8'); EYES = ('DVA4', 'PUB', 'AR'); DOSES = (997, 1994, 3988, 7976, 15952, 30000)
BANK, POOL = f'{LB}/script0211/out/BANK_v1_30k.npz', f'{LB}/p4mirror/big/HOSTS_P4M.npz'
PIN = {f'{FA}/code/proxy/px.py': '67bb90da11c0e5d52b5a8e9c57cb98b3', f'{FA}/code/proxy4/stem3.py': '2e1ba3f290e96fd6395a744c089e223b', BANK: 'be916f654a262a4170886c9ea559813e', POOL: '44d5a369fed4ccd6b6ce1483e554a3f4'}
PUBMD5 = {511: '01eca415b9bcdbea412531d51db54abc', 512: 'c592574b232acb17c102db3bac6fd9d8', 513: '6bae984514f0b2b1f0076ec6a6e814f4'}
stop = lambda m: sys.exit(f'REFUSED: {m}'); mb = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6; clock = lambda: f'{time.time() - T0:.0f} s, {mb():.0f} MB'
def md5f(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()
# ---------------------------------------------------------------- readers
def net_of():
    for p in list(PIN)[:2]: md5f(p) == PIN[p] or stop(f'{p} changed')
    sys.path[:0] = [f'{FA}/code/proxy', f'{FA}/code/proxy4']; import px, stem3
    a2 = types.SimpleNamespace(NETS=dict(S=(24, 48, 72, 96), L=(44, 88, 132, 176))); stem3.add(px, a2); torch.set_num_threads(1); cv2.setNumThreads(1); return lambda: px.build_net(a2.NETS['HS'])
def weights(arm, s): j, t = ARMS[arm]; return f"{FA}/data/pod_out/{j.format(s=s, a='b' if s == 513 else 'a')}/out/T3__{t}__0B__s{s}.pt"
def load(build, arm, s):
    f = weights(arm, s); arm != 'PUB' or md5f(f) == PUBMD5[s] or stop(f'PUB s{s} changed'); m = build(); m.load_state_dict(torch.load(f, map_location='cpu', weights_only=True)); return m.eval()
def run(m, X, st):
    """(n,17,128,128) grey, st (n,2) window median and IQR -> raw maps (n,128,128)"""
    with torch.no_grad(): return np.concatenate([m(torch.from_numpy(((x.astype(np.float32) - s[0]) / s[1])[None])).numpy() for x, s in zip(X, st)])          # one patch at a time: the 3D step unfolds 240 MB a patch (11 at once peaked at 4.4 GB)
blur = lambda p, s=1.5: cv2.GaussianBlur(p.astype(np.float32), (0, 0), s); sig = lambda z: 1 / (1 + np.exp(-np.clip(z, -50, 50)))
cells = lambda a: a.reshape(a.shape[:-2] + (G, CELL, G, CELL)).mean((-1, -3))
MID = np.zeros((N, N), bool); MID[24:-24, 24:-24] = True; MIDC = cells(MID.astype(float)).reshape(-1) == 1
# ---------------------------------------------------------------- paint: clear2.py 3914d948's today(), unchanged; prep.py's sdist, unchanged
XS, YS = (-7, -5, -3, -1, 1, 3, 5, 7, 11), (1, .833, .769, .667, .583, .500, .389, .269, 0); OFFS, AMP, TEX, KMED = (-1, 0, 1, 2), (.0647, .1040, .1243, .1040), .76, .75
def today(B, ins, sd, s, k=KMED):
    w = np.interp(sd, XS, YS); sup = w > 0; O = np.zeros(B.shape, np.float32)
    for o, A in zip(OFFS, AMP):
        z = s + o
        if 0 <= z < 17: m = (B[z][sup] * w[sup]).sum() / w[sup].sum(); O[z][sup] = k * A * B[z][ins].mean() * w[sup] * ((1 - TEX) + TEX * B[z][sup] / max(m, 1))
    return O
def sdist(K):
    K = K.astype(np.uint8); o = cv2.distanceTransform(1 - K, cv2.DIST_L2, cv2.DIST_MASK_PRECISE); i = cv2.distanceTransform(np.pad(K, 1), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]; return o - i
u8 = lambda z: np.clip(np.round(z), 0, 255).astype(np.uint8)
# ---------------------------------------------------------------- outlines, read as a stream so memory stays small
def pages(f, name, n1, fn):
    """rows 0..n1-1 of one array of an npz, 500 at a time -> fn(first row number, rows), joined"""
    with zipfile.ZipFile(f).open(name + '.npy') as h:
        v = np.lib.format.read_magic(h); sh, _, dt = (np.lib.format.read_array_header_1_0 if v == (1, 0) else np.lib.format.read_array_header_2_0)(h); k = int(np.prod(sh[1:])) * dt.itemsize; n1 = min(n1, sh[0]); o = []
        for i in range(0, n1, 500): c = min(500, n1 - i); o.append(fn(i, np.frombuffer(h.read(c * k), dt).reshape((c,) + tuple(sh[1:]))))
    return np.concatenate(o)
def cut(lab, rng, need, tries=30):
    """a random 128 px cut of a 160 px page with at least `need` ink px and bare px in the middle; None if there is none"""
    for _ in range(tries):
        y, x = rng.integers(0, 33, 2); q = lab[y:y + N, x:x + N]
        if (q & MID).sum() >= need and (~q & MID).sum() >= need: return q
# ---------------------------------------------------------------- my letters
def letters():
    Z = np.load(f'{LB}/fine/big/FM_clearB.npz'); place = Z['place']; win = Z['win']; rng = np.random.default_rng(893700); keep = np.array(sorted(sum([list(rng.permutation(np.flatnonzero(place == p))[:3]) for p in np.unique(place)], [])))          # real_grain.py's own 231
    w = win[keep].astype(str); return dict(i=keep, sd=Z['sd'][keep], bad=Z['bad'][keep], win=w, place=place[keep].astype(str), seg=np.array([x.split('_')[1] for x in w]))
def rows(f):
    A = np.load(f, mmap_mode='r'); off, sh, dt = A.offset, A.shape[1:], A.dtype; del A; n = int(np.prod(sh)); return lambda i: np.fromfile(f, dt, n, offset=off + int(i) * n * dt.itemsize).reshape(sh)
def window_stats(wins):
    """px.norm_stats' own numbers: median and IQR of every 8th papyrus px of the untouched window, all layers"""
    f = f'{OUT}/WALL_STATS.json'
    if not os.path.exists(f):
        kit = f'{FA}/data/teach/paris4/kits/kit_P4B'; st = json.load(open(f'{kit}/STORES.json'))['stores']; sv, PB = rows(f'{kit}/sv_0.npy'), rows(f'{kit}/pap_0.npy'); J = {}
        for w in sorted(set(wins)): i = st[w][1]; v = sv(i)[:, ::8, ::8]; p = np.unpackbits(PB(i), axis=-1).astype(bool)[::8, ::8]; a, m, b = np.percentile(v[:, p], [25, 50, 75]); J[w] = (float(m), float(max(b - a, 1)))
        json.dump(J, open(f, 'w'))
    J = json.load(open(f)); return np.array([J[w] for w in wins], np.float32)
def surfaces(wins):
    """lab fine's surf('B'): DVA4's own surface layer per window, the median where it never painted"""
    f = f'{OUT}/WALL_SURF.json'
    if not os.path.exists(f):
        z = np.load(f'{LB}/loop_r4/out/T0PRE_r4parent_B.npz'); H = np.load(f'{LB}/fine/big/HOST_B.npz')['H']; X = z['X']; o = {}
        for i, w in enumerate(z['win'].astype(str)):
            d = (X[i] != H[i]).any((1, 2))
            if d.sum() >= 2: o.setdefault(w, []).append(int(np.flatnonzero(d)[0]) + 1)
        s = {w: int(np.median(q)) for w, q in o.items()}; json.dump(dict(s=s, median=int(np.median(list(s.values())))), open(f, 'w')); del X, H
    J = json.load(open(f)); return np.array([J['s'].get(w, J['median']) for w in wins])
def patches(E, j): rd = rows(f'{LB}/fine/big/F_clearB.npy'); return lambda q: np.stack([rd(E['i'][k])[j] for k in q])
def painted(E, kind):
    """-> outlines (n,128,128) bool for P-new or P-own, one per patch, drawn once and kept"""
    n = len(E['i']); f = f'{OUT}/WALL_OUTLINES_{kind}.npz'
    if not os.path.exists(f):
        rng = np.random.default_rng([893720, kind == 'own']); src, tot = (BANK, 30000) if kind == 'new' else (POOL, 5120); pick = np.sort(rng.choice(tot, 3 * n, replace=False)); got = []
        def fn(i, a):
            for k in pick[(pick >= i) & (pick < i + len(a))]:
                q = cut(a[k - i].astype(np.uint8) == 1, rng, 200)
                if q is not None: got.append(q)
            return np.zeros(1)
        pages(src, 'lab', tot, fn); len(got) >= n or stop('too few outlines'); np.savez_compressed(f, o=np.packbits(np.stack([got[i] for i in rng.permutation(len(got))[:n]]), axis=-1))
    return np.unpackbits(np.load(f)['o'], axis=-1).astype(bool)
# ---------------------------------------------------------------- scores
def auc(a, b, wa, wb, win):
    """how often a beats b over all pairs of different windows"""
    c = (a[:, None] > b[None]) + .5 * (a[:, None] == b[None]); w = wa[:, None] * wb[None] * (win[:, None] != win[None]); return float((w * c).sum() / w.sum())
def even(pl, f=None):
    """places weigh the same; f: patches that count (the others get weight 0, so every redraw stays paired)"""
    u, k = np.unique(pl, return_inverse=True); f = np.ones(len(pl)) if f is None else np.asarray(f, float); return f / np.maximum(np.bincount(k, f)[k], 1)
enough = lambda masks: np.array([m.sum() >= 50 for m in masks])
def draws(pl, seg, B=2000, seed=893702, f=None):
    """weights of whole places and of whole segments, redrawn"""
    r = np.random.default_rng(seed); w = even(pl, f); o = []
    for g in (pl, seg): u, k = np.unique(g, return_inverse=True); o.append(np.stack([np.bincount(r.integers(0, len(u), len(u)), minlength=len(u))[k] * w for _ in range(B)]))
    return o
def boot_auc(A, B, W, win):
    """auc() under many weightings at once: A, B (n,), W (draws, n)"""
    c = ((A[:, None] > B[None]) + .5 * (A[:, None] == B[None])).astype(np.float32); m = (win[:, None] != win[None]).astype(np.float32); W = W.astype(np.float32); return ((W @ (c * m)) * W).sum(1) / np.maximum(((W @ m) * W).sum(1), 1e-9)
def interval(est, bs, vstart): return float(est), 2.31 * float(np.sqrt(max(np.var(b) for b in bs) + vstart))
def ln(t, e): return f'{t:44s} {e[0]:+.4f} [{e[0] - e[1]:+.4f}, {e[0] + e[1]:+.4f}]'
def word(e, up, hi, lo, mid='UNSETTLED'): return hi if e[0] - e[1] > 0 else lo if e[0] + e[1] < up else mid
def cell_auc(p, ink, bare):
    a = p[ink]; v = np.concatenate([a, p[bare]]); _, k, c = np.unique(v, return_inverse=True, return_counts=True); rank = (np.cumsum(c) - (c - 1) / 2)[k]; return float((rank[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * (len(v) - len(a))))
# ---------------------------------------------------------------- library on a map
soft = lambda M: np.stack([cv2.GaussianBlur(z.reshape(G, G), (0, 0), 1.).reshape(-1) for z in M])
class Library:
    """bank outlines x 4 pen widths x 3 strengths; a dose is a prefix of the bank. Kept as uint8 in 1/255: coverage M and its soft-edged form T"""
    def __init__(s, n, doses, grow=(0, 4, 8, 16), key=893710):
        s.A = np.zeros((n, 2, len(grow), G * G), np.uint8)
        def fn(i, a):
            o = s.A[i:i + len(a)]
            for j, lab in enumerate(a):
                q = cut(lab, np.random.default_rng([key, i + j]), 64); q = lab[16:-16, 16:-16] if q is None else q; D = cv2.distanceTransform((~q).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE); M = np.stack([cells((D <= g).astype(np.float32)).reshape(-1) for g in grow]); o[j, 0] = np.round(M * 255); o[j, 1] = np.round(soft(M) * 255)
            return np.zeros(1)
        pages(BANK, 'lab', n, fn); s.doses = doses; s.cuts = sorted(set(range(0, n, 1000)) | set(doses) | {0}); s.nw = len(grow)
    def part(s, lo, hi, which): return s.A[lo:hi, which].reshape(-1, G * G).astype(np.float32) / 255
    def own(s, P):
        """T' P T of every entry, once per kind of papyrus"""
        return np.concatenate([(lambda T: np.einsum('ij,ij->i', T @ P.astype(np.float32), T))(s.part(a, b, 1)) for a, b in zip(s.cuts, s.cuts[1:])])
    def read(s, X, q, rise, amps=(.5, 1., 1.5)):
        """X (n,1024) = (map - mean) P; rise (n,) mean ink rise for each patch -> {dose: (chance of ink per cell, evidence for any ink)}"""
        X = X.astype(np.float32); n = len(X); out = {}; top = np.full(n, -np.inf); num = np.zeros((n, G * G)); den = np.zeros(n)          # running soft-max, rescaled whenever a better entry turns up
        for lo, hi in zip(s.cuts, s.cuts[1:]):
            M = s.part(lo, hi, 0); h = (s.part(lo, hi, 1) @ X.T).astype(np.float64); qq = q[lo * s.nw:hi * s.nw, None]
            for am in amps: r = am * rise[None]; l = r * h - .5 * r * r * qq; t = np.maximum(top, l.max(0)); k = np.where(np.isfinite(top), np.exp(top - t), 0.); e = np.exp(l - t[None]); num = num * k[:, None] + e.T.astype(np.float32) @ M; den = den * k + e.sum(0); top = t
            if hi in s.doses: ev = top + np.log(den / (hi * s.nw * len(amps))); out[hi] = (num / den[:, None] * sig(ev)[:, None], ev)
        return out
def bare_model(Z, lag=12, floor=.1):
    """Z (n,32,32) maps of bare patches -> mean, precision (1024 x 1024): a level that differs by patch plus a stationary part"""
    m = float(Z.mean()); lev = Z.mean((1, 2)); R = Z - lev[:, None, None]; n = 2 * G; ac = lambda A: np.fft.irfft2((np.abs(np.fft.rfft2(A, s=(n, n))) ** 2).mean(0), s=(n, n)); c = ac(R) / np.maximum(np.round(ac(np.ones((1, G, G)))), 1); d = np.minimum(np.arange(n), n - np.arange(n)); t = np.where(d <= lag, np.cos(np.pi * d / (2 * (lag + 1))), 0); c = np.fft.irfft2(np.maximum(np.fft.rfft2(c * np.outer(t, t)).real, 0), s=(n, n))
    y, x = np.divmod(np.arange(G * G), G); S = c[(y[:, None] - y[None]) % n, (x[:, None] - x[None]) % n] + np.var(lev); S[np.diag_indices(G * G)] += floor * c[0, 0]; return m, np.linalg.inv(S)
# ---------------------------------------------------------------- steps
def one_set(build, name, arms, seeds, get, st, masks=None, bs=11):
    """every reader over one set of patches; saved per reader, so a stop loses little. masks: px to score; without them the blurred chance itself is kept (bare patches, scored under several outlines)"""
    n = len(st)
    for arm in arms:
        for s in seeds:
            f = f'{OUT}/WALL_{name}_{arm}_{s}.npz'
            if os.path.exists(f): continue
            m = load(build, arm, s); sc = np.empty(n, np.float32); mp = np.empty((n, G, G), np.float32); full = np.empty((n, N, N), np.float16) if masks is None else None
            for a in range(0, n, bs):
                q = np.arange(a, min(a + bs, n)); z = run(m, get(q), st[q]); mp[q] = cells(z)
                for k, i in enumerate(q):
                    p = blur(sig(z[k]))
                    if masks is None: full[i] = p
                    else: sc[i] = p[masks[i]].mean()
            np.savez(f + '.tmp.npz', map=mp, **(dict(full=full) if masks is None else dict(score=sc))); os.replace(f + '.tmp.npz', f); print(f'{name} {arm} {s}  {clock()}', flush=True)
def got(name, arm, s, masks=None):
    Z = np.load(f'{OUT}/WALL_{name}_{arm}_{s}.npz')
    if masks is None: return Z['score'].astype(float)
    F = Z['full'].astype(np.float32); return np.array([F[i][k].mean() for i, k in enumerate(masks)], float)
def setup():
    for p in PIN: md5f(p) == PIN[p] or stop(f'{p} changed')
    E = letters(); return E, window_stats(E['win']), net_of()
def px_of(E, O): return [o & MID & ~b for o, b in zip(O, E['bad'])]
def cmd_paint():
    E, st, build = setup(); S = surfaces(E['win']); near = patches(E, 1); O = {k: painted(E, k) for k in ('new', 'own')}; SD = {k: [sdist(o) for o in O[k]] for k in O}; I = {k: px_of(E, O[k]) for k in O}; print(f'{len(st)} patches, {len(set(E["place"]))} places, {len(set(E["seg"]))} segments, {len(set(E["win"]))} windows; surface layers {np.bincount(S).tolist()}; fewest scored px {min(k.sum() for k in I["new"] + I["own"])}; {clock()}', flush=True)
    get = lambda k, am: (lambda q: np.stack([u8(b + today(b, SD[k][i] <= 0, SD[k][i], S[i], am)) for i, b in zip(q, near(q).astype(np.float32))])); one_set(build, 'near', PAINTED, (511,), near, st)
    for am in (.75, .375, .1875): one_set(build, f'Pnew{am}', PAINTED, (511,), get('new', am), st, I['new'])
    w = even(E['place'], enough(I['new'])); A = {am: float(np.mean([auc(got(f'Pnew{am}', a, 511), got('near', a, 511, I['new']), w, w, E['win']) for a in PAINTED])) for am in (.75, .375, .1875)}; am = min(A, key=lambda z: abs(A[z] - .80)); json.dump(dict(mean_auc={str(z): v for z, v in A.items()}, strength=am), open(f'{OUT}/WALL_STRENGTH.json', 'w')); print('strength, chosen by the rule:', A, '->', am, flush=True)
    one_set(build, 'near', list(ARMS), SEEDS, near, st); [one_set(build, f'P{k}{am}', list(ARMS), SEEDS, get(k, am), st, I[k]) for k in ('new', 'own')]; print(f'PAINT DONE {clock()}')
def cmd_real(yes):
    t = open(yes).read(); ('the test page' in t and 'YES' in t.upper()) or stop('no the judge yes on file'); E, st, build = setup(); one_set(build, 'near', list(ARMS), SEEDS, patches(E, 1), st); one_set(build, 'letter', list(ARMS), SEEDS, patches(E, 0), st, px_of(E, E['sd'] <= 0)); [one_set(build, k, EYES, SEEDS, patches(E, j), st) for j, k in ((2, 'far1'), (3, 'far2'))]; print(f'REAL DONE {clock()}')
def curve(E, A, B, title, f):
    """A, B: {arm: (3 starts, n)} scores of ink and of bare patches -> the filed lines; returns the comparisons"""
    w = even(E['place'], f); W = draws(E['place'], E['seg'], f=f); V = {a: np.array([auc(x, y, w, w, E['win']) for x, y in zip(A[a], B[a])]) for a in A}; bs = {a: [np.mean([boot_auc(x, y, q, E['win']) for x, y in zip(A[a], B[a])], 0) for q in W] for a in A}; s2 = float(np.mean([V[a].var(ddof=1) for a in PAINTED])); print(f'\n{title}: how often ink beats bare papyrus (chance .500); {int((~f).sum())} patches with under 50 scored px left out'); D = {}
    for a in A: print('   ' + ln(a, interval(V[a].mean(), bs[a], s2 / 3)) + f'   starts {np.round(V[a], 3).tolist()}')
    for a, b in (('DVA1', 'PUB'), ('DVA4', 'DVA1'), ('DVA8', 'DVA4'), ('AR', 'DVA4')): D[a, b] = (V[a].mean() - V[b].mean(), [x - y for x, y in zip(bs[a], bs[b])], 2 * s2 / 3); print('   ' + ln(f'{a} minus {b}', interval(*D[a, b])))
    return D
def cmd_read(parts):
    E = letters(); J = json.load(open(f'{OUT}/WALL_STRENGTH.json')); am = J['strength']; print(f'{len(E["i"])} letters, {len(set(E["place"]))} places, {len(set(E["seg"]))} segments; paint strength {am}, {J["mean_auc"]}'); D = {}; I = dict(new=px_of(E, painted(E, 'new')), own=px_of(E, painted(E, 'own')), real=px_of(E, E['sd'] <= 0)); st = lambda f: {a: np.stack([f(a, s) for s in SEEDS]) for a in ARMS}
    for k, t, nm in (('new', 'P-new, PAINTED letters no reader saw', f'Pnew{am}'), ('own', "P-own, PAINTED, the readers' own training outlines", f'Pown{am}')) + ((('real', 'R, REAL clear letters', 'letter'),) if 'R' in parts else ()): D[k] = curve(E, st(lambda a, s: got(nm, a, s)), st(lambda a, s: got('near', a, s, I[k])), t, enough(I[k]))
    e = interval(*D['new']['DVA8', 'DVA4']); print('\nWORD, part P:', word(e, .01, 'STILL LEARNING ITS PAINT', 'FLAT ON ITS OWN PAINT'))
    if 'R' in parts: a, b = D['new']['DVA8', 'DVA4'], D['real']['DVA8', 'DVA4']; d = interval(a[0] - b[0], [x - y for x, y in zip(a[1], b[1])], a[2] + b[2]); print('   ' + ln('8x over 4x: on paint minus on real', d)); print('WORD, part R:', 'THE PAINT IS THE WALL' if e[0] - e[1] > 0 and d[0] - d[1] > 0 else 'NOT SHOWN')
    if 'L' in parts: cmd_lib(E, am)
def library_on(E, LI, qs, A, B, m, P, C, ink, bare, w):
    """one reader: maps of ink patches A and bare patches B -> L1 per patch for raw, best blur and each dose; evidence per dose"""
    n = len(C); ok = (ink.sum(1) >= 8) & (bare.sum(1) >= 8); T = soft(C.astype(np.float32)); XA, XB = ((Z.reshape(n, -1) - m) @ P for Z in (A, B)); h, q = np.einsum('ij,ij->i', T, XA), np.einsum('ij,ij->i', T @ P, T); bl = {b: np.stack([z.reshape(-1) if not b else blur(z, b).reshape(-1) for z in A]) for b in (0, 1, 2, 4)}; one = lambda M: np.array([cell_auc(M[i], ink[i], bare[i]) if ok[i] else np.nan for i in range(n)]); lb = {b: one(bl[b]) for b in bl}; rise = np.empty(n); best = np.empty(n)
    for g in set(E['seg']): te = E['seg'] == g; tr = ~te; rise[te] = max(h[tr].sum() / q[tr].sum(), 1e-3); b = max(lb, key=lambda z: (lb[z][tr & ok] * w[tr & ok]).sum()); best[te] = lb[b][te]
    o = LI.read(np.concatenate([XA, XB]), qs, np.concatenate([rise, rise])); return dict(raw=lb[0], blur=best) | {d: one(o[d][0][:n]) for d in o}, {d: (o[d][1][:n], o[d][1][n:]) for d in o}, float(rise.mean())
def cmd_lib(E, am):
    LI = Library(DOSES[-1], DOSES); print(f'\nlibrary of {len(LI.A)} unique letters x 4 pen widths built, {clock()}', flush=True); W = draws(E['place'], E['seg']); w = even(E['place']); mp = lambda k, a, s: np.load(f'{OUT}/WALL_{k}_{a}_{s}.npz')['map']; R = {}; bad = cells(E['bad'].astype(np.float32)).reshape(len(E['i']), -1) > 0; sets = (('R, REAL clear letters', 'letter', E['sd'] <= 0), ('P-new, painted, beside', f'Pnew{am}', painted(E, 'new')))
    for ey in EYES:
        for s in SEEDS:
            m, P = bare_model(np.concatenate([mp('far1', ey, s), mp('far2', ey, s)])); qs = LI.own(P)
            for t, k, O in sets: C = cells(O.astype(np.float32)).reshape(len(O), -1); R[t, ey, s] = library_on(E, LI, qs, mp(k, ey, s), mp('near', ey, s), m, P, C, (C >= .75) & ~bad & MIDC, (C <= .25) & ~bad & MIDC, w)
            print(f'   {ey} {s} read, {clock()}', flush=True)
    CMP = (('30x minus best blur', DOSES[-1], 'blur'), ('30x minus 1x', DOSES[-1], DOSES[0]), ('30x minus 4x', DOSES[-1], DOSES[2]))
    for t, _, _ in sets:
        f = np.isfinite(R[t, EYES[0], SEEDS[0]][0]['raw']); mean = lambda ey, k: np.array([(R[t, ey, s][0][k][f] * w[f]).sum() / w[f].sum() for s in SEEDS]); bt = lambda ey, k: [np.mean([(V[:, f] @ R[t, ey, s][0][k][f]) / V[:, f].sum(1) for s in SEEDS], 0) for V in W]; s2 = {nm: float(np.mean([(mean(ey, a) - mean(ey, b)).var(ddof=1) for ey in EYES])) for nm, a, b in CMP}          # start variance pooled over the three eyes
        for ey in EYES:
            Q = [R[t, ey, s] for s in SEEDS]; print(f'\n{t}, {ey} eyes, {int(f.sum())} letters. L1, ink against bare inside a patch: raw {mean(ey, "raw").mean():.4f}, best blur {mean(ey, "blur").mean():.4f}, library', {d: round(float(mean(ey, d).mean()), 4) for d in DOSES}, f'mean rise {np.mean([q[2] for q in Q]):.2f}'); D = {}
            for nm, a, b in CMP: D[nm] = interval((mean(ey, a) - mean(ey, b)).mean(), [u - v for u, v in zip(bt(ey, a), bt(ey, b))], s2[nm] / 3); print('   ' + ln(nm, D[nm]))
            sh = lambda j: {d: round(float(np.mean([(w * (q[1][d][j] > 0)).sum() / w.sum() for q in Q])), 3) for d in DOSES}; print('   L2 letter against bare papyrus', {d: round(float(np.mean([auc(*q[1][d], w, w, E['win']) for q in Q])), 3) for d in DOSES}); print('   the library sees ink in bare patches', sh(1), '| in letters', sh(0)); print('   WORDS' + (':' if t[0] == 'R' and ey == 'DVA4' else ' (beside):'), word(D['30x minus best blur'], .005, 'THE LIBRARY HELPS', "THE LIBRARY DOESN'T HELP"), '|', word(D['30x minus 1x'], .005, 'MORE UNIQUE LETTERS HELP', "MORE UNIQUE LETTERS DON'T HELP"), flush=True)
    print(clock())
def cmd_test():
    ok = []; say = lambda t, c: (ok.append(bool(c)), print('PASS' if c else 'FAIL', t, flush=True)); r = np.random.default_rng(1); src, me = (open(f).read().split('\n') for f in (f'{LB}/fine/code/clear2.py', os.path.abspath(__file__))); body = lambda t: [x for x in t[next(i for i, l in enumerate(t) if l.startswith('def today(')):][:8] if '"""' not in x][:6]; con = lambda t: next(l for l in t if l.startswith('XS, YS')); say('the painter and its constants are a word-for-word copy', body(src) == body(me) and con(src) == con(me))
    build = net_of(); say('the reader has 515,034 weights', sum(p.numel() for p in build().parameters()) == 515034); X = r.integers(60, 140, (11, L, N, N)).astype(np.uint8); one = np.array([[100., 60.]] * 11, np.float32)
    for a in ARMS: z = run(load(build, a, 512), X[:2], one[:2]); say(f'{a} loads and gives a finite map', z.shape == (2, N, N) and np.isfinite(z).all())
    m = load(build, 'DVA4', 511); t = time.time(); run(m, X, one); print(f'     {(time.time() - t) / 11:.3f} s a patch, {mb():.0f} MB'); x, y = r.normal(size=60), r.normal(size=60) - 1; w = np.ones(60); wi = np.arange(60) // 2; v = np.mean([(p > q) for i, p in enumerate(x) for j, q in enumerate(y) if wi[i] != wi[j]]); say('AUC equals a plain count, slow and fast form', abs(auc(x, y, w, w, wi) - v) < 1e-12 and abs(boot_auc(x, y, w[None], wi)[0] - v) < 1e-5); f = np.arange(60) != 7; x2, y2 = x.copy(), y.copy(); x2[7] = y2[7] = np.nan; pl = np.arange(60) // 3; wf = even(pl, f); say('a patch without scored px changes nothing', abs(auc(x2, y2, wf, wf, wi) - auc(x[f], y[f], even(pl[f]), even(pl[f]), wi[f])) < 1e-12 and np.isfinite(boot_auc(x2, y2, draws(pl, pl, 5, f=f)[0], wi)).all()); p = np.round(r.random(50), 1); q = r.random(50) < .4; say('cell AUC equals a plain count', abs(cell_auc(p, q, ~q) - np.mean([(a > b) + .5 * (a == b) for a in p[q] for b in p[~q]])) < 1e-9)
    LI = Library(2000, (250, 1000, 2000)); M0 = LI.part(0, 2000, 0).reshape(2000, 4, -1); say('outlines are streamed and filled, wider pens cover more', (M0[:, 0].max(1) > 0).all() and (np.diff(M0.sum(2), axis=1) >= -1e-3).all()); noise = lambda n: np.stack([cv2.GaussianBlur(e, (0, 0), 1.2)[8:-8, 8:-8] * 4 for e in r.normal(size=(n, G + 16, G + 16))]) + .3 * r.normal(size=(n, 1, 1)); Z0 = noise(400); mu, P = bare_model(Z0); c0 = (Z0 - Z0.mean((1, 2))[:, None, None]).var(); Z = noise(300).reshape(300, -1) - mu; s2 = np.einsum('ij,ij->i', Z @ P, Z).mean() / 1024 + .1 * c0 * np.trace(P) / 1024; say(f'the study of bare maps fits fresh bare maps (squared strength per cell plus the floor\'s share {s2:.2f}, should be 1)', abs(s2 - 1) < .15)
    k = r.integers(0, 2000, 80); M = M0[k, 0]; Z = noise(160); Z[:80] += .6 * soft(M).reshape(80, G, G); X = (Z.reshape(160, -1) - mu) @ P; qs = LI.own(P); o = LI.read(X, qs, np.full(160, .6)); h = np.concatenate([LI.part(a, a + 500, 1).astype(float) @ X.T for a in range(0, 2000, 500)]); l = np.concatenate([a * .6 * h - .5 * (a * .6) ** 2 * qs[:, None] for a in (.5, 1., 1.5)]); e = np.exp(l - l.max(0)); full = sum(e[i * 8000:(i + 1) * 8000].T.astype(np.float32) @ M0.reshape(-1, 1024) for i in range(3)) / e.sum(0)[:, None]; ev = l.max(0) + np.log(e.sum(0) / len(e)); say('the running library equals the one-piece formula', np.abs(o[2000][0] - full * sig(ev)[:, None]).max() < 1e-4 and np.abs(o[2000][1] - ev).max() < 1e-2)
    g = [i for i in range(80) if (M[i] >= .75).sum() >= 8]; c = lambda A: float(np.mean([cell_auc(A[i], M[i] >= .75, M[i] <= .25) for i in g])); print('     planted letters: raw', round(c(Z.reshape(160, -1)), 3), 'blurred', [round(c(np.stack([blur(z, b).reshape(-1) for z in Z])), 3) for b in (1, 2, 4)], 'library', {d: round(c(o[d][0]), 3) for d in o}, '| sees ink in letters, bare', {d: (float((o[d][1][:80] > 0).mean().round(2)), float((o[d][1][80:] > 0).mean().round(2))) for d in o}); say('a library that holds the true outline beats the raw map', c(o[2000][0]) > c(Z.reshape(160, -1)) + .02); say('on bare maps it mostly says no ink', (o[2000][1][80:] > 0).mean() < .3)
    say(f'peak memory under 1 GB ({mb():.0f} MB)', mb() < 1000)
    print(f'{sum(ok)} of {len(ok)} PASS, {clock()}'); sys.exit(0 if all(ok) else 1)
if __name__ == '__main__': c = sys.argv[1]; cmd_test() if c == 'test' else cmd_paint() if c == 'paint' else cmd_real(sys.argv[2]) if c == 'real' else cmd_read(sys.argv[2]) if c == 'read' else stop('test | paint | real FILE | read P|PRL')

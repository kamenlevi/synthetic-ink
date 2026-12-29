"""apart.py (lab dress, night of 23 Dec): WHAT TEACHES IN FITTED FOREIGN INK? One donor stroke, one bare place of 0139, and on it, px for px in the same outline, every arm:
  raw    the donor's stroke with its own papyrus as it is           grey   the same, one number a layer added so that its papyrus meets the ground (nothing else)
  grain  the map donor -> 0139 (17 x 17 a wave), the donor's own mean grey put back        all    map and grey fitted (= fit1)
  shape  no foreign ink: 0139's own look, measured on the draw's 38 strokes, painted into the outline (lab ownink's paint.py)
  shape2 the same with the DONOR's look (measured on its mapped strokes)      none  the untouched ground CALLED ink there: must give nothing
Twins by the same steps from the donor's bare papyrus (shape, shape2, none: the untouched ground). Labels alike in all arms: ink = outline less 1.5 px where the piece lies whole, bare = the piece in the twin, all else unknown.
  apart.py cut SIDE DRAW [DONOR N]   SIDE learn (OWNINK's teaching side) | judge (the two sides change places) -> teach/SIDE_DRAW_DONOR_ARM.npz: lin.py's 68 numbers a block of 8 px (16 bit) and labels
  apart.py place SIDE DRAW          38 strokes in place, and 600 strokes (yardstick), 300 crops with ink and 300 bare each, by teach.py
  apart.py eyes                     the second side's judge: crops of real strokes from the 'learn' windows, which never judged"""
import sys, os, json, time, resource; H = 'LABS/dress'; os.chdir(H); os.environ.setdefault('OMP_NUM_THREADS', '1'); sys.path.insert(0, H); import dress as D; sys.path.insert(0, f'{H}/pin2'); import numpy as np, cv2, own as O, maker as M, teach as E, lin; assert M.__file__.startswith(f'{H}/pin2')
T, Z = O.T, O.Z; ARMS = ('raw', 'grey', 'grain', 'all', 'shape', 'shape2', 'none'); J = json.load(open('pin2/sides.json')); E.side = lambda s: J[s]; OUT = f'{H}/teach'; GR = (slice(0, 5), slice(5, 11), slice(11, 17))
def save(f, X, Y): np.savez(f + '.tmp.npz', X=X.astype(np.float16), Y=Y.astype(np.uint8)); os.replace(f + '.tmp.npz', f + '.npz')
def look(P):
    """paint.py's: grey by layer and strength of grain of each stroke less its nearest bare papyrus"""
    o, n = [], []
    for p in P:
        h = M.home(p)
        if h is None: continue
        y0, x0 = p.at.min(0) // 4 * 4; y1, x1 = np.minimum(p.at.max(0) // 4 * 4 + 4, O.W); c = np.s_[y0:y1, x0:x1]; m = O.quarter((O.edt(p.w.lab[c] == p.k) > 1)).mean((1, 3)); m = np.where(m > .5, m, 0)
        if m.sum() < 8: continue
        g = np.s_[:, y0 // 4:y1 // 4, x0 // 4:x1 // 4]; f = lambda a: (a[g] * m).sum((1, 2)) / m.sum(); o.append((f(p.w.low) - h[0], np.clip(f(p.w.grain) - h[1], -1, 1))); n.append(p.n)
    return o, np.cumsum(n) / np.sum(n)
def paint(v, K, q):
    o = (v != 0).all(0); a = cv2.GaussianBlur(K.astype(np.float32), (0, 0), 1.5) * o; d, e = q; f = np.moveaxis(v.astype(np.float32), 0, -1); b = [cv2.GaussianBlur(f, (0, 0), s) for s in (3., 6.)]; k = lambda j: np.exp(np.concatenate([np.full(z.stop - z.start, e[j + i]) for i, z in enumerate(GR)]) / 2); u = b[1] + d + (f - b[0]) * k(0) + (b[0] - b[1]) * k(3); x = np.clip(np.rint(f + a[..., None] * (u - f)), 1, 255); return np.where(o, np.moveaxis(x, -1, 0), v).astype(np.uint8)
def donors(name, side):
    N = json.load(open(f'{O.A}/{name}/names.json')); half = lambda i: (N[i]['seg'] == 'PLACE') == (side == 'learn') if name == 'new0841a' else True
    return [(name, i) for i in range(len(N)) if half(i) and not (name == 'new0841a' and i in (26, 27, 29, 30, 31, 34))]
def cut(side, d, donor='new0841a', n=300, most=9):
    t = time.time(); r = np.random.default_rng([d, 41, len(side)]); st = dict(np.load(f'out/ST_{donor[3:7]}_{side}.npz')); ho = dict(np.load(f'out/ST_0139_{side}.npz')); dr = D.Dresser(st, ho, 'full'); own = M.Side(J[side], 38, d); la, wa = look(own.P); S = M.Side(J[side], 1, d); S.bank, P = [], []; back = {}
    w = donors(donor, side)
    for k in r.permutation(len(w))[:most]:
        a = O.Win(*w[k]); q = D.Dressed(a, dr); ps = [p for p in O.pieces(a) if p.n <= 10000]; q.lab = a.lab; type(q).grain = O.Win.grain; back[id(q)] = a
        for p in ps: p.w = q
        S.bank.append(q); P += ps
    S.P = P; S.all = len(P); S.n = np.array([p.n for p in P], float); S.cum = np.cumsum(S.n) / S.n.sum(); lb, wb = look(P); print(side, d, donor, len(P), 'donor strokes,', len(la), 'own strokes measured; own look, grey by layer', np.median([a for a, _ in la], 0).round(1).tolist(), 'donor', np.median([a for a, _ in lb], 0).round(1).tolist(), f'{time.time() - t:.0f} s', flush=True)
    off = (dr.md - dr.mh).astype(np.float32)[:, None, None]; X = {a: np.zeros((2 * n, 144, 68), np.float16) for a in ARMS}; L = np.zeros((2 * n, 144), np.uint8); R = []; gap = {a: [] for a in ARMS}
    for i in range(n):
        q = M.make(S, dict(w='soft', tries=300, best=3), i, 1000 + d); k, y, x, gi, gy, gx, bi, by, bx, top = q['rec']; a, G, K = q['a'], q['ground'], q['K']; one = (a >= 1) & (G > 0).all(0); near = (a > .3) & (O.edt(~K) >= 6) & (G > 0).all(0)
        if near.sum() < 150: near = (a > .1) & ~K & (G > 0).all(0)
        fit = lambda v: np.clip(v.astype(np.float32) + (O.prof(G, near) - O.prof(v, near))[:, None, None], 1, 255); hr, br = back[id(P[k].w)].cut(y, x), back[id(S.bank[bi])].cut(by, bx); hf, bf = q['home'], q['bare']; la_, lb_ = (l[min(int(np.searchsorted(c, u)), len(l) - 1)] for l, c, u in ((la, wa, r.random()), (lb, wb, r.random()))); back_ = lambda v: np.clip(v.astype(np.float32) + off, 1, 255)
        C = dict(raw=(O.mix(G, hr, a), O.mix(G, br, a)), grey=(O.mix(G, fit(hr), a), O.mix(G, fit(br), a)), grain=(O.mix(G, back_(hf), a), O.mix(G, back_(bf), a)), all=(O.mix(G, fit(hf), a), O.mix(G, fit(bf), a)), shape=(paint(G, K & one, la_), G), shape2=(paint(G, K & one, lb_), G), none=(G, G))
        l = np.full((2, T, T), 255, np.uint8); ink = one & K & (O.edt(K) > 1.5); l[0][ink] = 1; l[1][one] = 0; L[2 * i:2 * i + 2] = E.blocks(l).reshape(2, 144); R.append(q['rec'])
        for m, (u, v) in C.items(): X[m][2 * i:2 * i + 2] = lin.feats(np.stack([u, v])); ok = ink.sum() > 50; gap[m].append(u[:, ink].mean(1, dtype=float) - v[:, ink].mean(1, dtype=float) if ok else np.full(Z, np.nan))
    os.makedirs(OUT, exist_ok=True)
    for m in ARMS: save(f'{OUT}/{side}_{d}_{donor}_{m}', X[m], L)
    np.save(f'{OUT}/{side}_{d}_{donor}_rec.npy', R); print('ink less twin by layer', {m: np.nanmean(gap[m], 0).round(1).tolist() for m in ('raw', 'all', 'shape', 'shape2', 'none')}); print(side, d, donor, n, 'pairs', len({q[0] for q in R}), 'strokes; ink blocks', int((L == 1).sum()), 'bare', int((L == 0).sum()), f'{time.time() - t:.0f} s peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30:.2f} GB APART CUT DONE', flush=True)
def place(side, d):
    for n in (38, 600): E.keep = lambda f, V, L: save(f'{OUT}/{side}_{d}_place{n}', lin.feats(V), E.blocks(L).reshape(-1, 144)); E.cut('place', 'x', n, d, 300)
def eyes(name='eyes'):
    r = np.random.default_rng([4, 6]); X, Y, K = [], [], []; q = J['learn']['real'] + J['learn']['bank'] if name == 'eyes' else json.load(open('out/FRESH_A.json')); per = 12 if name == 'eyes' else 26
    for k, a in enumerate(q):
        w = O.Win(*a); P = [p for p in O.pieces(w)]; n = t = 0; V = []
        while P and n < per and t < 60 * per:
            t += 1; p = P[int(r.integers(len(P)))]; at = O.view(p, r)
            if at is None: continue
            l = w.b[at[0]:at[0] + T, at[1]:at[1] + T]
            if (O.inner(l) == 0).sum() < 1500: continue
            V.append(w.cut(*at)); Y.append(l.copy()); K.append(k); n += 1
        if V: X.append(lin.feats(np.array(V)))
    save(f'{OUT}/judge_{name}', np.concatenate(X), E.blocks(np.array(Y)).reshape(-1, 144)); np.save(f'{OUT}/judge_{name}_w.npy', K); print('EYES', len(K), 'crops of', len(set(K)), 'windows DONE')
def take(d):
    """side 'learn': lab ownink's own cuts of the 38 and the 600 strokes (same program, same seeds), numbers and labels as they lie on the T9"""
    for n in (38, 600): f = f'DISK/Prizes/OWNINK/teach/place_x_{n}_{d}'; save(f'{OUT}/learn_{d}_place{n}', np.load(f + '_feats.npy'), E.blocks(np.load(f + '_l.npy')).reshape(-1, 144))
    print('TAKEN', d)
def main(a): dict(cut=lambda: cut(a[1], int(a[2]), *(a[3:4]), **(dict(n=int(a[4])) if len(a) > 4 else {})), place=lambda: place(a[1], int(a[2])), take=lambda: take(int(a[1])), eyes=eyes, freshA=lambda: eyes('freshA'))[a[0]]()
if __name__ == '__main__':          # many "A;B;C": one after another in one process
    a = sys.argv[1:]; [main(q.split()) for q in ([' '.join(a)] if a[0] != 'many' else a[1].split(';'))]

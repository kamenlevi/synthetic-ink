"""maker.py (lab ownink): made crops of PHerc 0139, one PAIR a number: a piece of stroke laid on other bare papyrus of the roll, and its twin, the same steps with bare papyrus.
  make(side, way, i, seed) -> dict(ink, twin, home, ground: uint8 (17, T, T); a: weight; K: the stroke's px; lab, labt: labels; rec)
WAYS: band = along the cheapest line, grain cut hard, slow brightness blended; free = the same, but the line may run anywhere from 6 to 44 px off the stroke, pushed about by chance, so that its shape doesn't tell the stroke's. v0 = lab grow's version 0 (fade from 16 to 24 px, grey untouched)."""
import os, sys, json; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import numpy as np; import own as O; from own import T, Z, W, inner, edt, prof
WAYS = dict(v0=dict(w='soft', tries=300, best=3), keep=dict(w='soft', mix='keep', tries=300, best=3), cut=dict(w='cut', tries=300, best=3), ring=dict(w='soft', near='ring', tries=300, best=3), cutring=dict(w='cut', near='ring', tries=300, best=3), band=dict(w='cut', mix='band', near='ring', tries=1500, best=3, under=1.), free=dict(w='cut', mix='band', near='ring', tries=1500, best=3, under=1., full=40, end=44, wander=16), self=dict(w='cut', mix='band', near='ring', tries=1500, best=3, under=1., twin='ground'), wide=dict(w='cut', mix='band', near='ring', tries=1500, best=3, under=1., full=36, end=56, sure=30), like=dict(w='cut', mix='band', near='ring', tries=1500, best=3, under=3., full=36, end=56, sure=20, grain=20., collar=1))          # wide: 30 px or more of the stroke's own papyrus stay round it
def low(w, y, x): return w.low[:, y // 4:y // 4 + 32, x // 4:x // 4 + 32]
class Side:
    def __init__(s, d, strokes=38, seed=0):
        """d: lists of windows by role. strokes: how many pieces the bank may use, drawn once"""
        B = d['bank']; k0 = 7 * seed % len(B); s.bank, P = [], []          # whole windows one after another until the strokes are there: few strokes come from few places, as 0211's do
        for q in B[k0:] + B[:k0]:
            w = O.Win(*q); s.bank.append(w); P += [p for p in O.pieces(w) if p.n <= d.get('largest', 10000)]          # 0139's marks run larger than 0211's 38 pieces
            if len(P) >= strokes: break
        s.ground = [O.Win(*q) for q in d['ground']]; r = np.random.default_rng([seed, 38]); s.all = len(P); s.P = [P[k] for k in sorted(r.permutation(len(P))[:strokes])]; s.n = np.array([p.n for p in s.P], float); s.cum = np.cumsum(s.n) / s.n.sum()
def spots(w, need, tol=1.):
    """corners (blocks of 4 px) at which the whole outline 'need' (32 x 32, bool) lies on bare open papyrus"""
    k = need.astype(np.float32); m = O.cv2.matchTemplate(w.bare4.astype(np.float32), k, O.cv2.TM_CCORR); return np.argwhere(m >= k.sum() - .5 * tol)
def look(wins, need, q, ring, want, wring, top, r, tries, best, near, apart=None, under=0., grain=None):
    """bare places for an outline: brightest layer within one of 'top'; by lot among the 'best' nearest to what is wanted: the mean grey by layer under the piece ('mean'), or block by block along the seam ('ring'), then with 'under' times the first added: a twin's papyrus must also lie as deep as the papyrus round the stroke does, or the depth tells ink from bare"""
    good = []; R = np.nonzero(ring > 0); rw = ring[R]
    for j in r.permutation(len(wins))[:6]:
        w = wins[j]; c = spots(w, need); c = c[(c % (w.tiles // 4) <= (w.tiles - T) // 4).all(1)] if w.tiles else c; c = c[r.permutation(len(c))[:tries // 6]]
        if apart is not None: c = c[[not apart(w, 4 * y, 4 * x) for y, x in c]] if len(c) else c
        if not len(c): continue
        yy, xx = np.nonzero(q > 0); z = w.low[:, c[:, 0, None] + yy, c[:, 1, None] + xx].astype(np.float32) @ q[yy, xx]; ok = np.abs(z.argmax(0) - top) <= 1; c, z = c[ok], z[:, ok]          # all places of a window at once
        if not len(c): continue
        gr = grain[1] * np.abs(w.grain[:, c[:, 0, None] + yy, c[:, 1, None] + xx] @ q[yy, xx] - grain[0][:, None]).mean(0) if grain else np.zeros(len(c), np.float32)          # grey steps for every log unit of grain that is missing or too much
        if near == 'ring' and len(c) > 40:          # a coarse look on every seventh block and third layer, then the exact score of the best 40
            a, b = R[0][::7], R[1][::7]; e = (np.abs(w.low[::3][:, c[:, 0, None] + a, c[:, 1, None] + b].astype(np.float32) - wring[::3][:, None, a, b]) @ rw[::7]).sum(0) * 7 * Z / 6 + (under * np.abs(z - want[:, None]).mean(0) if under else 0) + gr; k = np.sort(np.argpartition(e, 40)[:40]); c, z, gr = c[k], z[:, k], gr[k]
        d = np.abs(z - want[:, None]).mean(0) if near == 'mean' else (np.abs(w.low[:, c[:, 0, None] + R[0], c[:, 1, None] + R[1]].astype(np.float32) - wring[:, None, R[0], R[1]]) @ rw).sum(0) + (under * np.abs(z - want[:, None]).mean(0) if under else 0)
        d = d + gr; good += [(float(d[i]), int(j), int(4 * c[i, 0]), int(4 * c[i, 1])) for i in np.argsort(d, kind='stable')[:best]]
    if not good: return None
    good.sort(); return good[int(r.integers(min(best, len(good))))]
def make(s, way, i, seed=0):
    if way in ('quilt', 'sheet'):
        import quilt as Q; s.G = getattr(s, 'G', None) or Q.guides(most=120, seed=seed); return Q.make(s, s.G, i, seed, dict(sheet=1, tries=1500) if way == 'sheet' else {})
    o = WAYS[way] if isinstance(way, str) else way; r = np.random.default_rng([seed, i, 211])
    for _ in range(60):
        k = int(np.searchsorted(s.cum, r.random())); p = s.P[min(k, len(s.P) - 1)]; at = O.view(p, r)
        if at is None: continue
        y, x = at; K, d, e, op = O.outline(p, y, x); a = O.soft(d, e, op, o.get('full', 16), o.get('end', 24)); v = p.w.cut(y, x); f = a >= 1; top = int(prof(v, f).argmax())
        if not 1 <= top <= 13: continue
        need = O.quarter(a > 0).any((1, 3)); q = O.quarter(f).mean((1, 3)); q = (q / q.sum()).astype(np.float32); ring = O.quarter((a > 0) & (a < 1)).mean((1, 3)); ring = (ring / max(ring.sum(), 1e-6) / Z).astype(np.float32); c = np.s_[y:y + T, x:x + T]; far = p.w.bare[c] & (d > 30); want = prof(v, far) if far.sum() > 400 else prof(v, p.w.bare[c] & (d > 8)) if (p.w.bare[c] & (d > 8)).sum() > 100 else None
        gw_ = None
        if o.get('collar'):          # the papyrus right beside the stroke says how deep and how grainy ground and twin must be: what is left between ink and bare is then the ink
            by = p.w.b[c] == 0; col = by & (d > 4) & (d <= 28); col = col if col.sum() > 300 else by & (d > 4) & (d <= 60)
            if col.sum() < 300: continue
            want = prof(v, col); qc = O.quarter(col).mean((1, 3)); gw_ = ((O.grain(v) * qc).sum((1, 2)) / qc.sum(), o['grain'])
        if want is None: continue
        wring = O.quarter(v).mean((2, 4), dtype=np.float32); near = o.get('near', 'mean')
        g = look(s.ground, need, q, ring, want, wring, top, r, o['tries'], o['best'], near, lambda w, a_, b_: w.open4[a_ // 4:a_ // 4 + 32, b_ // 4:b_ // 4 + 32].mean() < .8, o['under'] if gw_ else 0., gw_)
        if g is None: continue
        gw = s.ground[g[1]]; G = gw.cut(*g[2:]); wr = O.quarter(G).mean((2, 4), dtype=np.float32) if near == 'ring' else wring
        own_ = o.get('twin') == 'ground'; T_ = s.ground if own_ else s.bank          # way 'self': the twin's papyrus from the ground's own windows: what is found then is the seam alone, not another sheet's kind
        b = look(T_, need, q, ring, want, wr, top, r, o['tries'], o['best'], near, (lambda w, a_, b_: not (w is gw and abs(a_ - g[2]) < T and abs(b_ - g[3]) < T)) if own_ else None, under=o.get('under', 0.), grain=gw_)
        if b is None: continue
        bw = T_[b[1]]; B = bw.cut(*b[2:]); a1 = a; g_ = int(prof(G, f).argmax())
        if abs(g_ - top) > 1 or abs(int(prof(B, f).argmax()) - g_) > 1: continue          # stroke, ground and twin meet within one layer, counted px by px
        if o['w'] == 'cut':
            cost = sum(np.abs(O.cv2.blur(x_.astype(np.float32) - y_.astype(np.float32), (3, 3))) for V in (v, B) for x_, y_ in zip(V, G)); u = 0 if not o.get('wander') else O.cv2.GaussianBlur(r.standard_normal((T, T)).astype(np.float32), (0, 0), 14.); u = u * 0 if not o.get('wander') else (u - u.min()) / np.ptp(u) * o['wander']; sure = d <= (o.get('sure', 8) if not o.get('wander') else 6 + u); sure &= a > .5; m = O.seam(cost, sure, (a <= .02) & ~sure); m &= a > 0; a1 = O.cv2.blur(m.astype(np.float32), (3, 3)); a1[a <= 0] = 0
        lay = O.keep if o.get('mix') == 'keep' else (lambda G_, v_, _: np.where(G_ > 0, O.bands(G_, v_, m, a > 0), G_).astype(np.uint8)) if o.get('mix') == 'band' else O.mix; gl = gw.b[g[2]:g[2] + T, g[3]:g[3] + T]; lab = np.where(a1 >= 1, np.where(K, 1, np.where(p.w.b[c] == 0, 0, 255)), np.where(edt(a1 <= 0) <= 12, 255, gl)).astype(np.uint8); labt = np.where(a1 >= 1, 0, np.where(lab == 1, 0, lab)).astype(np.uint8)
        return dict(ink=lay(G, v, a1), twin=lay(G, B, a1), home=v, bare=B, ground=G, a=a1, K=K & (a1 >= 1), lab=lab, labt=labt, src=np.where(a1 >= 1, s.bank.index(p.w) * W * W + (y + np.arange(T))[:, None] * W + x + np.arange(T), -1), srct=np.where(a1 >= 1, b[1] * W * W + (b[2] + np.arange(T))[:, None] * W + b[3] + np.arange(T), -1), rec=(k, y, x, g[1], g[2], g[3], b[1], b[2], b[3], top))
    raise RuntimeError('sixty strokes without a place')
def real(s, r, ink, wins, P=None):
    """an untouched crop: with ink = the same view of a stroke that isn't in the bank, little other ink in it; without = bare papyrus"""
    for _ in range(400):
        if ink:
            p = P[int(r.integers(len(P)))]; at = O.view(p, r)
            if at is None: continue
            y, x = at; w = p.w; c = np.s_[y:y + T, x:x + T]
            if ((w.b[c] == 1) & (w.lab[c] != p.k)).mean() > .02 or w.open[c].mean() < .8: continue
            return w.cut(y, x), w.lab[c] == p.k
        w = wins[int(r.integers(len(wins)))]; y, x = (int(v) * 4 for v in r.integers(0, (W - T) // 4 + 1, 2)); c = np.s_[y:y + T, x:x + T]
        if inner(w.bare[c]).mean() < .8 or (w.b[c] == 1).any() or w.open[c].mean() < .8: continue
        return w.cut(y, x), np.zeros((T, T), bool)
    raise RuntimeError('no real crop')
if __name__ == '__main__':
    import time, resource; side, way, n = sys.argv[1], sys.argv[2], int(sys.argv[3]); t = time.time(); S = Side(json.load(open(f'{O.H}/sides.json'))[side]); print(side, 'pieces in the bank', len(S.P), 'of', S.all, 'ink px', int(S.n.sum()), f'cm2 {S.n.sum() * (9.362e-4) ** 2:.3f}; open in {time.time() - t:.1f} s', flush=True)
    t = time.process_time(); R = [make(S, way, i) for i in range(n)]; print(way, f'{(time.process_time() - t) / n * 1e3:.0f} core ms a pair;', len({q["rec"][0] for q in R}), 'pieces used; peak', round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30, 2), 'GB'); D = np.array([prof(q['ink'], q['K']) - prof(q['twin'], q['K']) for q in R if q['K'].sum() > 200]).mean(0); print('ink less twin by layer', D.round(1))

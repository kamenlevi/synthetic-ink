"""The difference list, CT part (PLAN_TEACHING_PAINTER D2-D5, the judge (56)): real ink against painted ink, no reader. Public TRAIN, training halves of A only; V2, the 33 windows, A's scores and 0211 are not opened.
One TRIPLE per painted letter, all three with the SAME outline K: REAL = the letter at its own place; PAINTED = A's painted crop of that letter as a reader gets it (main4so.Ink.use: strength and depth laws); BLANK = the painted crop's papyrus before painting (same segment). Every number is taken the same way in all three: inside K against blank-labelled papyrus 8-30 px away.
Units: grey values minus the window's median, over its IQR (what a reader sees). A number counts as ink only as far as it differs from BLANK. Letters weighted .45 / .35 / .20 by class; 95 % ranges from 2,000 bootstraps over surface components.
DIFFERENT = the 95 % range of PAINTED - REAL leaves out 0. CONTROL = the same test between two random halves of the REAL letters' places, 200 splits: how often the line cries 'different' with nothing there.
"""
import argparse, json, os, sys, time; H = os.path.dirname(os.path.abspath(__file__)); P4 = os.path.dirname(H) if os.path.exists(f'{os.path.dirname(H)}/main4so.py') else H; sys.path[:0] = [H, P4]; import cv2, numpy as np
BANDS = ((0, 1), (1, 2), (2, 4), (4, 8)); EDGE = np.array([-99, -4, -2, 0, 2, 4, 8, 14, 20]); MIXW = np.array([.45, .35, .20]); NB = 2000
blur = lambda a, s: a if s == 0 else np.moveaxis(cv2.GaussianBlur(np.ascontiguousarray(np.moveaxis(a, 0, -1)), (0, 0), s, borderType=cv2.BORDER_REFLECT).reshape(a.shape[1], a.shape[2], a.shape[0]), -1, 0)
def lean(q):
    """weights for the ink's depth (unit length) and for the 5 layers with the least ink"""
    w = np.asarray(q, float); far = np.zeros(17); far[np.argsort(np.abs(w))[:5]] = .2; return (w / np.sqrt((w ** 2).sum())).astype(np.float32), far.astype(np.float32)
def measure(X, K, N, sd, q):
    """X (17,h,w) normalised; K ink outline; N nearby blank; sd = signed distance to the outline (negative inside) -> dict of plain numbers"""
    w, far = q; o = {'profile': X[:, K].mean(1) - X[:, N].mean(1)}; m = np.tensordot(w, X, 1)[None]; o['strength'] = float(m[0][K].mean() - m[0][N].mean()); B = [blur(X, s) for s in (0, 1, 2, 4, 8)]; b = [blur(m, s) for s in (0, 1, 2, 4, 8)]
    for i, (lo, hi) in enumerate(BANDS):
        d, e = B[i] - B[i + 1], (b[i] - b[i + 1])[0]; o[f'texture all layers {lo}-{hi} px'] = float(np.log(d[:, K].var(1).mean() / d[:, N].var(1).mean())); o[f'texture ink depth {lo}-{hi} px'] = float(np.log(e[K].var() / e[N].var()))
    base = m[0][N].mean(); o['edge'] = np.array([m[0][(sd > a) & (sd <= z)].mean() - base if ((sd > a) & (sd <= z)).any() else np.nan for a, z in zip(EDGE[:-1], EDGE[1:])])
    f = np.tensordot(far, X, 1)[None]; g = [blur(f, s) for s in (0, 4, 8)]; c = lambda a, z, M: float(np.corrcoef(a[0][M], z[0][M])[0, 1]); o['link with deep layers, fine'] = c(b[0] - b[3], g[0] - g[1], K); o['link with deep layers, coarse'] = c(b[3], g[1], K)
    z = X[:, K]; k = z - z.mean(1, keepdims=True); C = k @ k.T / K.sum(); r = C / np.sqrt(np.outer(np.diag(C), np.diag(C))); o['neighbouring layers move together'] = float(np.diag(r, 1).mean()); o['skew of values'] = float((k ** 3).mean() / (k ** 2).mean() ** 1.5); return o
SCAL = ['strength'] + [f'texture {a} {l}-{h} px' for a in ('all layers', 'ink depth') for l, h in BANDS] + ['link with deep layers, fine', 'link with deep layers, coarse', 'neighbouring layers move together', 'skew of values']
def weights(b, g, G):
    """per bootstrap (and, first row, all letters): weight of every letter, classes at .45 / .35 / .20, places redrawn"""
    r = np.random.default_rng(56); n = np.concatenate([np.ones((1, G)), np.stack([np.bincount(r.integers(0, G, G), minlength=G) for _ in range(NB)])]); W = n[:, g].astype(float)
    for i in range(3):
        s = W[:, b == i].sum(1, keepdims=True); W[:, b == i] *= np.divide(MIXW[i], s, out=np.zeros_like(s), where=s > 0)
    return W / W.sum(1, keepdims=True)
rng95 = lambda v: [float(v[0]), *map(float, np.nanpercentile(v[1:], [2.5, 97.5]))]
def compare(R, P, B, W):
    """one number per letter, three kinds -> mean of each, painted - real, and the spread between letters beyond BLANK's"""
    m = lambda a: W @ a; v = lambda a: W @ a ** 2 - (W @ a) ** 2; mr, mp, mb = m(R), m(P), m(B); er, ep = v(R) - v(B), v(P) - v(B); o = dict(real=rng95(mr), painted=rng95(mp), blank=rng95(mb), diff=rng95(mp - mr), real_effect=rng95(mr - mb), painted_effect=rng95(mp - mb)); o['different'] = not o['diff'][1] <= 0 <= o['diff'][2]; o['spread_real'], o['spread_painted'] = rng95(np.sqrt(np.maximum(er, 0))), rng95(np.sqrt(np.maximum(ep, 0))); d = rng95(ep - er); o['spread_diff'] = d; o['spread_different'] = not d[1] <= 0 <= d[2]; return o
def control(R, b, g, G, n=200):
    """two random halves of the places, REAL against REAL: share of splits whose 95 % range leaves out 0 (normal range from place means)"""
    w = MIXW[b] / np.maximum(np.bincount(b, minlength=3), 1)[b]; hit = 0; r = np.random.default_rng(57); S = np.bincount(g, w, G); M = np.bincount(g, w * R, G)
    for _ in range(n):
        h = r.random(G) < .5; e = []
        for x in (h, ~h): t = M[x].sum() / S[x].sum(); e.append((t, ((M[x] - t * S[x]) ** 2).sum() / S[x].sum() ** 2))
        hit += abs(e[0][0] - e[1][0]) > 1.96 * np.sqrt(e[0][1] + e[1][1])
    return hit / n
def analyse(T, b, g):
    """T = {kind: [measure dicts]}; b = class of each letter; g = place of each letter"""
    u, g = np.unique(np.asarray(g), return_inverse=True); b = np.asarray(b); G = len(u); W = weights(b, g, G); O = dict(letters=len(b), places=G, lines={}); A = lambda k, n: np.array([x[n] for x in T[k]], float)
    for n in SCAL: O['lines'][n] = compare(A('REAL', n), A('PAINTED', n), A('BLANK', n), W) | dict(control_false_alarms=control(A('REAL', n), b, g, G))
    r, p, z = (A(k, 'profile') for k in ('REAL', 'PAINTED', 'BLANK')); mr, mp = W @ (r - z), W @ (p - z); c = [float(np.corrcoef(a, e)[0, 1]) for a, e in zip(mr, mp)]; tot = lambda a: (W @ a ** 2 - (W @ a) ** 2).sum(1); lag = [int(np.argmax([np.dot(np.roll(e, k)[4:-4], a[4:-4]) for k in range(-4, 5)]) - 4) for a, e in zip(mr, mp)]; x = np.sqrt(np.maximum(tot(p) - tot(z), 0)) / np.sqrt(np.maximum(tot(r) - tot(z), 1e-9)); O['depth'] = dict(real=mr[0].round(3).tolist(), painted=mp[0].round(3).tolist(), correlation=rng95(np.array(c)), layers_to_move_painted=[lag[0], *map(int, np.percentile(lag[1:], [2.5, 97.5]))], spread_between_letters_painted_over_real=rng95(x))
    r, p, z = (A(k, 'edge') for k in ('REAL', 'PAINTED', 'BLANK')); f = lambda a: np.stack([(W * ok) @ np.where(ok, np.nan_to_num(a[:, i]), 0) / (W * ok).sum(1) for i in range(a.shape[1]) for ok in [np.isfinite(r[:, i] + p[:, i] + z[:, i])]], 1); e, h = f(r - z), f(p - z); core = slice(0, 2); sh = lambda a: a / a[:, core].mean(1, keepdims=True); d = sh(h) - sh(e); O['edge'] = dict(bins_px=[f'{a} to {c}' for a, c in zip(EDGE[:-1], EDGE[1:])], real=e[0].round(3).tolist(), painted=h[0].round(3).tolist(), shape_diff=[rng95(d[:, i]) for i in range(d.shape[1])]); return O
def show(O, name=''):
    f = lambda d: f'{d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]'; print(f"\n{name}: {O['letters']} letters, {O['places']} places"); print(f"  {'':36s}{'real - blank':>28s}{'painted - blank':>28s}{'painted - real':>28s}   false alarms between real halves")
    for n, q in O['lines'].items(): print(f"  {n:36s}{f(q['real_effect']):>28s}{f(q['painted_effect']):>28s}{f(q['diff']):>28s}   {q['control_false_alarms']:.0%}{'   DIFFERENT' if q['different'] else ''}"); print(f"  {'   spread between letters':36s}{f(q['spread_real']):>28s}{f(q['spread_painted']):>28s}{'':28s}{'   SPREAD DIFFERENT' if q['spread_different'] else ''}")
    d, e = O['depth'], O['edge']; print('  depth, real   ', d['real']); print('  depth, painted', d['painted']); print(f"  depth: correlation {f(d['correlation'])}; move painted by {d['layers_to_move_painted']} layers; spread between letters, painted / real {f(d['spread_between_letters_painted_over_real'])}"); print('  edge bins (px)', e['bins_px']); print('  edge, real    ', e['real']); print('  edge, painted ', e['painted']); print('  edge shape, painted - real:', '; '.join(f(x) for x in e['shape_diff']))
def region(K, lab0):
    sd = cv2.distanceTransform((~K).astype(np.uint8), cv2.DIST_L2, 5) - cv2.distanceTransform(K.astype(np.uint8), cv2.DIST_L2, 5); return sd, lab0 & (sd >= 8) & (sd <= 30)
def triples(pack, split, inkroot, c, limit=None):
    import a3data as A, items3, main4so as M; cg5, px, a2, run = A.frozen(); D = A.Data(pack, int(c[0])); ink = M.Ink(f'{inkroot}/ink_{c}', c, pack, D, A.md5f(split), False); P = items3.cg5.Pack(pack, int(c[0]), 'train'); z = np.load(f'{inkroot}/ink_{c}/UNIT.npz'); q = lean(z['ink']); r0 = np.random.default_rng([56, A.CELLS.index(c)]); first = {}
    for i in r0.permutation(len(ink.I)): first.setdefault(int(ink.I[i, 2]), int(i))
    T, b, g, sc, skip = {k: [] for k in ('REAL', 'PAINTED', 'BLANK')}, [], [], [], dict(no_paint=0, small=0)
    for j in sorted(first)[:limit]:
        i = first[j]; r = ink.I[i]; s, h = P.names[r[3]], P.names[r[6]]; K, _, _ = items3.outline(P, r); e = None
        for t in range(50):
            rg = np.random.default_rng([5600, i, t]); k0 = M.U.shift(rg, ink.L['depth'][f'{ink.m} {ink.sc[i]}']); _, _, k, f, _ = M.U.draw(ink.L, ink.m, ink.sc[i], ink.t[i], k0, int(rg.integers(2 ** 62)))
            if k is not None: e = f * M.mv(ink.D[i] / 128., k); break
        if e is None: skip['no_paint'] += 1; continue
        cut = lambda a, y, x: np.array(a[..., y:y + 160, x:x + 160]); V, Bx = cut(D.V(s), r[4], r[5]), cut(D.V(h), r[7], r[8]); al = cut(px.allow_of(D.T(s), D.P(s)), r[4], r[5]); sd, N = region(K, al); _, Nh = region(K, ink.lab[i] == 0)
        if min(N.sum(), Nh.sum()) < 200 or K.sum() < 100: skip['small'] += 1; continue
        st = {n: px.norm_stats(D, [n])[0] for n in (s, h)}; nm = lambda a, n: ((a.astype(np.float32) - st[n][0]) / st[n][1])
        T['REAL'].append(measure(nm(V, s), K, N, sd, q)); T['PAINTED'].append(measure(nm(ink.crop(Bx, i, e), h), K, Nh, sd, q)); T['BLANK'].append(measure(nm(Bx, h), K, Nh, sd, q)); b.append(int(r[0])); g.append(D.seg[s]); sc.append(ink.sc[i])
    return T, b, g, sc, skip
def main():
    p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'ink', 'out')]; p.add_argument('--cells', default='0A,0B,1A,1B'); p.add_argument('--limit', type=int); a = p.parse_args(); import a3data as A; assert A.md5f(a.split) == '9a50c243ad3e181ed336c78768dbcb63', 'REFUSED: another split'; cv2.setNumThreads(2); T = {k: [] for k in ('REAL', 'PAINTED', 'BLANK')}; b, g, sc, m = [], [], [], []; t0 = time.time()
    for c in a.cells.split(','): t, x, y, z, skip = triples(a.pack, a.split, a.ink, c, a.limit); [T[k].extend(t[k]) for k in T]; b += x; g += y; sc += z; m += [1 - int(c[0])] * len(x); print(f'{c}: {len(x)} letters, left out {skip}, {time.time() - t0:.0f} s', flush=True)
    b, g, sc, m = map(np.array, (b, g, sc, m)); O = {}; pick = lambda ok: analyse({k: [v[i] for i in np.flatnonzero(ok)] for k, v in T.items()}, b[ok], g[ok]); print("TUNING AND DIAGNOSIS ONLY, not a result. Per painted letter, given real outlines and a painter trained on real letters. Painters' strength and depth laws as used in A.")
    for n, ok in [('ALL', np.ones(len(b), bool))] + [(f'painter {q}', m == q) for q in (0, 1)] + [(s, sc == s) for s in sorted(set(sc))]:
        if ok.sum() > 50 and len(set(g[ok])) > 5 and set(b[ok]) == {0, 1, 2}: O[n] = pick(ok); show(O[n], n)
    json.dump(dict(code=A.md5f(os.path.abspath(__file__)), cells=a.cells, limit=a.limit, groups=O), open(a.out + '.tmp', 'w'), indent=1); os.replace(a.out + '.tmp', a.out)
if __name__ == '__main__': main()

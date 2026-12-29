"""depth.py (lab depth, 24 Dec 2026): how deep does the papyrus lie in a flat sheet's layers? From the raw layers and the mask alone: no label, no map, no net, no picture.
  find(V, k, home)  V uint8 [L, H, W], k bool [H, W] = open px, home = index where the sheet is expected (0211: 9.5 of 23)
                    -> dict per cell of 32 px: d (depth of the papyrus' brightest layer, steps of .5), sure (0 to 1), other (depth of a second sheet, nan = none)
  How: (1) a cell's profile = mean grey of the open px of the 96 px round it, layer by layer; (2) likeness of the profile, slid along the layers, to the form of one papyrus sheet (TEMPLATE.npz, from public PHerc 0139), times its height against the sheet's usual; (3) a weak pull towards home; (4) one depth map for the whole sheet that likes smooth changes and takes a jump only for a strong reason (semi-global matching, eight directions); (5) sure = how much worse the best depth 3 or more layers away would be; 0 where the profile isn't like a sheet (likeness under .8) or is ragged from layer to layer.
  depth.py learn | tune | test N I | say        rule: the test page B"""
import os, sys, glob, time, json; os.environ.setdefault('OMP_NUM_THREADS', '1'); sys.dont_write_bytecode = True; import numpy as np; from scipy.ndimage import uniform_filter, map_coordinates
H = os.path.dirname(os.path.abspath(__file__)); C = 32; HALF = 5; ST = .5; PAR = dict(p1=.04, p2=.6, pull=.01, low=.8, amp=.2, rough=.7)
def cells(V, k):
    """mean grey of the open px, cells of 32 px summed over the 96 px round them -> [L, h, w], share of open px"""
    L, a, b = V.shape; h, w = a // C, b // C; V, k = V[:, :h * C, :w * C], k[:h * C, :w * C]; n = k.reshape(h, C, w, C).sum((1, 3)).astype(np.float32); s = np.stack([np.where(k, v, 0).reshape(h, C, w, C).sum((1, 3), dtype=np.float64) for v in V]); box = lambda x: uniform_filter(x, 3, mode='constant') * 9; N = box(n); return np.stack([box(x) for x in s]) / np.maximum(N, 1), N / (9 * C * C)
def template(): return np.load(f'{H}/TEMPLATE.npz')['t']          # grey over depth -HALF .. HALF in steps of .5, mean 0, spread 1
def like(P, T):
    """P [L, h, w] -> likeness times height for every depth of the grid [D, h, w]; at the ends of the stack only the layers that are there (6 at least) are compared"""
    L = len(P); g = np.arange(0, L - 1 + ST / 2, ST); z = np.arange(L); S = np.zeros((len(g), *P.shape[1:]), np.float32); A = np.zeros_like(S); x = np.arange(-HALF, HALF + ST / 2, ST)
    for i, d in enumerate(g):
        j = z[np.abs(z - d) <= HALF]
        if len(j) < 6: continue
        t = np.interp(j - d, x, T); t = t - t.mean(); q = P[j] - P[j].mean(0); a = np.tensordot(t, q, 1) / (t @ t); r = a * np.sqrt(t @ t) / np.sqrt((q * q).sum(0) + 1e-6 + 1.); S[i], A[i] = r, a
    return g, S, A
def sgm(E, ok, p1, p2):
    """cost E [D, h, w]; the eight directions' path costs summed. p1 a step of .5, p2 at most for a jump"""
    D, h, w = E.shape; i = np.arange(D); J = np.minimum(np.abs(i[:, None] - i[None]) * p1, p2).astype(np.float32); O = np.zeros_like(E); E = np.where(ok, E, 0)
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (-1, -1), (1, -1), (-1, 1)):
        R = np.zeros_like(E)
        if dy == 0:
            for x in range(w)[::dx]: u = x - dx; R[:, :, x] = E[:, :, x] + (0 if not 0 <= u < w else (lambda q: (q[None] + J[..., None]).min(1) - q.min(0))(R[:, :, u]))
        else:
            for y in range(h)[::dy]:
                R[:, y] = E[:, y]; u = y - dy
                if 0 <= u < h: x = np.arange(w); g = (x - dx >= 0) & (x - dx < w); q = R[:, u, x[g] - dx]; R[:, y, x[g]] += (q[None] + J[..., None]).min(1) - q.min(0)
        O += R
    return O / 8
def find(V, k, home, T=None, par=PAR, prof=None):
    P, n = prof or cells(V, k); ok = n > .3; T = template() if T is None else T; g, S, A = like(P, T); m = S.max(0); a = A.max(0); u = np.median(a[ok & (m > .5)]) if (ok & (m > .5)).any() else 1.; s = np.clip(S, 0, 1) * np.clip(A / max(u, 1e-3) / par['amp'], 0, 1); E = -s + par['pull'] * (g[:, None, None] - home) ** 2; F = sgm(E.astype(np.float32), ok, par['p1'], par['p2']); b = F.argmin(0); d = g[b]; far = np.abs(g[:, None, None] - d) >= 3; best = F.min(0); gap = np.where(far, F, np.inf).min(0) - best; own = np.take_along_axis(S, b[None], 0)[0]; ro = np.abs(np.diff(P, 2, 0)).mean(0) / (P.std(0) + 1); sure = np.where(ok, np.clip(gap / .5, 0, 1) * (own > par['low']) * (ro < par['rough']), 0.); o = np.where(np.abs(g[:, None, None] - d) >= 7, s, 0); j = o.argmax(0); other = np.where(ok & (o.max(0) > .6), g[j], np.nan); return dict(d=np.where(ok, d, np.nan), sure=sure, other=other, ok=ok, own=own, n=n)
def windows(R):
    """windows of 96 px (3 x 3 cells): middle depth, how sure (middle value), layers from the lowest to the highest cell"""
    h, w = (np.array(R['d'].shape) // 3); q = lambda x: x[:h * 3, :w * 3].reshape(h, 3, w, 3).transpose(0, 2, 1, 3).reshape(h, w, 9); import warnings; warnings.simplefilter('ignore'); d = q(R['d']); return np.nanmedian(d, -1), np.median(q(R['sure']), -1), np.nanmax(d, -1) - np.nanmin(d, -1), np.nanmedian(q(R['other']), -1), q(R['ok']).mean(-1)
def plain(P): return P.argmax(0).astype(float)
def places(which): return [f for f in sorted(glob.glob(f'{H}/pub/P139_??.npz')) if int(os.path.basename(f)[5:7]) % 2 == which]
def load(f): V = np.load(f)['v28']; return V, (V != 0).any(0)
def learn():
    """the form of a sheet: 0139's even places, each cell laid on its own brightest layer (looked for within 6 of the middle), twice more on the form itself"""
    X = [cells(*load(f)) for f in places(0)]; P = np.concatenate([p[:, n > .8].reshape(28, -1) for p, n in X], 1); x = np.arange(-HALF, HALF + ST / 2, ST); d = 6 + P[6:21].argmax(0).astype(float); print('cells', P.shape[1], 'brightest layer', np.percentile(d, [5, 25, 50, 75, 95]))
    for r in range(4):
        g = np.stack([np.interp(q + x, np.arange(28), p) for p, q in zip(P.T, d) if HALF <= q <= 27 - HALF]); t = g.mean(0); t = (t - t.mean()) / t.std(); G, S, _ = like(P[:, :, None], t); f = (G >= 6) & (G <= 21); d = G[f][S[f][:, :, 0].argmax(0)]
    print('form', np.round(t[::2], 2), '| its highest point', x[t.argmax()]); np.savez(f'{H}/TEMPLATE.npz', t=t, x=x)
def neighbour(V, k, U, at, far, bright, g):
    """papyrus of another place laid beside the sheet: its middle 'far' layers off, 'bright' times as bright; beyond the half way line it replaces what was there"""
    L = len(V); o = V.astype(np.float32); c = at + far; m = at + far / 2; z = np.arange(L); s = np.sign(far); a = np.clip((z - m) * s / 1.5 + .5, 0, 1)[:, None, None]; src = np.clip(np.rint(g + (z - c)), 0, len(U) - 1).astype(int); return np.clip(o * (1 - a) + U[src] * bright * a, 0, 255).astype(np.uint8)
def one(f, others, seed, par=PAR):
    """all planted tests on one place, 17 layers seen -> rows (test, amount, sure windows, right, all windows, plain right)"""
    V, k = load(f); P28 = cells(V, k); T = template(); r = find(None, None, 13.5, T, par, P28); D, s, _, _, ok = windows(r); base = ok > .8; O = []; g = np.random.default_rng(seed); med = float(np.nanmedian(r['d']))
    def add(what, amount, R, true, P): d, u, _, _, _ = windows(R); b = base & np.isfinite(d) & (s > .5) & (true >= 2) & (true <= 14); y = b & (u > .5); pl = np.median(plain(P)[:d.shape[0] * 3, :d.shape[1] * 3].reshape(d.shape[0], 3, d.shape[1], 3).transpose(0, 2, 1, 3).reshape(*d.shape, 9), -1); O.append((what, amount, int(y.sum()), int((y & (np.abs(d - true) <= 1)).sum()), int(b.sum()), int((b & (np.abs(pl - true) <= 1)).sum()), int((y & (np.abs(d - true) > 4)).sum())))
    mid = int(round(med)) - 8
    for n in range(-6, 7):
        f0 = mid + n
        if 0 <= f0 <= 11: p = P28[0][f0:f0 + 17], P28[1]; add('shift', -n, find(None, None, 8., T, par, p), D - f0, p[0])
    for far in (-13, -11, -9, 9, 11, 13):
        U, ku = load(others[g.integers(len(others))]); u = float(np.nanmedian(find(None, None, 13.5, T, par, cells(U, ku))['d'])); q = float(g.choice([1., 1.15, 1.3])); W = neighbour(V, k, U, med, far, q, u); f0 = int(np.clip(round(med + far * .35) - 8, 0, 11)); W = W[f0:f0 + 17]; p = cells(W, k); add('neighbour', far, find(None, None, 8., T, par, p), D - f0, p[0])
    j = g.permutation(28)[:17]; p = P28[0][j], P28[1]; _, u, _, _, _ = windows(find(None, None, 8., T, par, p)); O.append(('none', 0, int((base & (u > .5)).sum()), 0, int(base.sum()), 0, 0)); return O
def report(O, name):
    K = {}; [K.setdefault((a, b), []).append(r) for a, b, *r in O]; bad = []
    for (a, b), r in sorted(K.items()): y, good, n, pl, jump = np.sum(r, 0); print(f'{name} {a:9s} {b:+3d}: windows {n:5d}, sure {y / max(n, 1):.2f}, of these right {good / max(y, 1):.3f}, more than 4 off {jump / max(y, 1):.3f} | plain brightest layer right {pl / max(n, 1):.2f}')
    S = {a: np.sum([r for (x, _), q in K.items() if x == a for r in q], 0) for a in ('shift', 'neighbour', 'none')}; w = min(np.sum(r, 0)[1] / max(np.sum(r, 0)[0], 1) for (a, _), r in K.items() if a == 'shift'); print(name, 'T1 worst shift right', round(w, 3), 'PASS' if w >= .9 else 'FAIL', '| sure', round(S['shift'][0] / S['shift'][2], 2), 'PASS' if S['shift'][0] >= .5 * S['shift'][2] else 'BLIND', '| T2 jumps', round(S['neighbour'][4] / max(S['neighbour'][0], 1), 3), 'PASS' if S['neighbour'][4] <= .05 * S['neighbour'][0] else 'FAIL', 'plain right', round(S['neighbour'][3] / S['neighbour'][2], 2), '| T3 unsure', round(1 - S['none'][0] / max(S['none'][2], 1), 3), 'PASS' if S['none'][0] <= .2 * S['none'][2] else 'FAIL')
if __name__ == '__main__':
    c = sys.argv[1]; t0 = time.time()
    if c == 'learn': learn()
    elif c == 'tune': n, i = int(sys.argv[2]), int(sys.argv[3]); F = places(0); par = dict(PAR, **json.loads(sys.argv[4])) if len(sys.argv) > 4 else PAR; report([r for q, f in enumerate(F) if q % n == i for r in one(f, [x for x in F if x != f], q, par)], 'EVEN ' + json.dumps(par))
    elif c == 'test': n, i = int(sys.argv[2]), int(sys.argv[3]); F = places(1); json.dump([r for q, f in enumerate(F) if q % n == i for r in one(f, [x for x in F if x != f], 100 + q)], open(f'{H}/TEST_{i}of{n}.json', 'w')); print('part', i, 'done')
    elif c == 'say': report([r for f in sorted(glob.glob(f'{H}/TEST_*of*.json')) for r in json.load(open(f))], 'ODD')
    print(round(time.time() - t0, 1), 's')

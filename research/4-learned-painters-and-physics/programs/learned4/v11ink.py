"""lab learned4 v11ink.py: REAL 0139 STROKES IN 0211's LOOK, FOR READERWORK v11 (coord/READERWORK9.md, 22 Dec 13:29). Never leaves this Mac. Opens nothing of 0211 by itself: the caller hands it the papyrus.
Ink: 326 clear letters of 0139 (scanned with 0211's settings) with labels moved onto the ink: 213 of lab ink139 (ink139/big, X_MOVED) + 113 of learned4/code/pack139.py (T9, P139). Every letter goes WHOLE, in its own outline. BANK=new in the environment: the second set is N139 (cut213.py: every clear letter of 0139's 213 further windows) instead of P139.
put(host, free, rng) -> dict(ink, bare, K, ..) or None. host (17, h, w) uint8, any size from 128 up; free (h, w) bool = papyrus that may be covered (visible, not 'unknown').
  bare twin = a bare spot of the same 0139 window in the SAME outline, at the same place, through the same steps with the same numbers. Outside the outline + 6 px both are the host, byte for byte. Label: ink 1 / bare 0 inside the outline (the judge 13:32:31, point 2), nothing said by this program about the rest.
THE LOOK, per pair (lab ink0211's setting C, hostx.py 3f094895, made to fit the spot): (1) the smooth part (blur 24 px) is squeezed in depth by dz round the sheet, 1.55 +- .15, so a 58 um sheet becomes about 40 um; (2) the texture is scaled by ONE factor for letter and twin: the host ring's own strength over the donors', times 1 to 1.5 at random, because nobody knows whether 0211's ink is as weak as its papyrus' pattern; (3) every layer is moved to the host's level on the ring 6 to 16 px outside; (4) full inside the outline, fading to 0 at 6 px. Turned by 0 or 180 degrees or mirrored only (fibres keep their direction), never up or down. No lining up of single sheets (LOOK_0211.md: it smears the ink); dl moves ALL patches by the same whole number of layers.
look_pair(ink, bare, c, dz, tex): the same look for anybody's pair on 0139 papyrus (the painter lab's quilts); all its numbers come from the bare one.
"""
import os, sys
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ[v] = '1'
import hashlib, time, resource, numpy as np, cv2; cv2.setNumThreads(1); H = 'LABS/'; sys.path.insert(0, f'{H}/ink0211/code'); import hostx as HX; NL, N = 17, 128; SETC = dict(dz=1.55, tex=.4, nxt=.2); RIM = 6
assert hashlib.md5(open(HX.__file__, 'rb').read()).hexdigest() == '3f094895af0b6b95aa89314be220fb51', 'hostx.py changed'
G24 = lambda a: cv2.GaussianBlur(a, (0, 0), 24., borderType=cv2.BORDER_REFLECT_101)
def smooth(V): X = V.astype(np.float32); ok = (X > 0).astype(np.float32); return np.stack([G24(X[l] * ok[l]) / np.maximum(G24(ok[l]), .02) for l in range(NL)])
TOP, END = 235., 252.
knee = lambda z: np.where(z > TOP, TOP + (END - TOP) * np.tanh((z - TOP) / (END - TOP)), z)          # a gentle top instead of burnt px (lab inkspec 14:12:24), same curve for letter and twin
def down(z, k): p = np.arange(NL) - k; return z if k == 0 else z[np.where(p < 0, -p, np.where(p > NL - 1, 2 * (NL - 1) - p, p))]          # the whole patch k layers deeper, mirrored at the pack's ends: ONE number for all pairs, where the hosts' frame differs from 0139's
def top(p): s = p.copy(); s[1:-1] = .25 * p[:-2] + .5 * p[1:-1] + .25 * p[2:]; return int(s[2:12].argmax()) + 2          # r0211b.top
def look_pair(ink, bare, c=None, dz=1.55, tex=.4, nxt=.2):
    """hostx for a pair: layer c and the next sheet's rise are read on the bare one and used for both, so they can't tell ink"""
    mb = smooth(bare); c = top(mb.mean((1, 2))) + .5 if c is None else c; q = HX.squeeze(mb, c, dz)[0]; add = np.zeros(NL)
    if nxt is not None: p = q.mean((1, 2)); j = int(p[2:13].argmax()) + 2; g = j + int(p[j:min(j + 7, NL)].argmin()); r = np.zeros(NL); r[g:] = np.minimum((np.arange(NL)[g:] - g) / 4., 1.) * nxt * (p[j] - p[g]); add = np.maximum(r - (p - p[g]) * (np.arange(NL) >= g), 0)
    f = lambda V, m, z: np.where(V > 0, np.clip(np.rint(z + add[:, None, None] + tex * (V - m)), 1, 255), 0).astype(np.uint8); mi = smooth(ink); return f(ink, mi, HX.squeeze(mi, c, dz)[0]), f(bare, mb, q)
class Bank:
    def __init__(s):
        new = os.environ.get('BANK', 'old') == 'new'; a, b = f'{H}/ink139/big', 'DISK/LAB_LEARNED4/' + ('N139' if new else 'P139'); A, B = np.load(f'{a}/META.npz'), np.load(f'{b}/META.npz'); s.L, s.F, s.X = np.load(f'{a}/X_MOVED.npy', mmap_mode='r'), np.load(f'{a}/X_bare.npy', mmap_mode='r'), np.load(f'{b}/X.npy', mmap_mode='r'); s.n0 = len(A['win']); s.sd = np.concatenate([A['sd'], B['sd']]).astype(np.float32); s.bad = np.concatenate([A['bad'], B['bad']]); s.win = np.concatenate([A['win'].astype(str), B['win'].astype(str)]); s.place = np.concatenate([np.char.add('L_', A['place'].astype(str)), np.char.add('N_' if new else 'P_', B['place'].astype(str))]); s.n = len(s.win); K = np.load(f'{H}/learned4/out/MARKS_L.npz'); s.mark = np.concatenate([K['mark'], [f'{w}_{y}_{x}' for w, (y, x) in zip(B['win'].astype(str), B['yx'][:, 0])]]); s.area = np.concatenate([K['area'], B['area']]); s.mid = np.unique(s.mark, return_inverse=True)[1]; s.use = np.zeros(s.n, int); s.ok = [i for i in range(s.n) if s.area[i] <= 60000 and s.fine(i)]          # marks over 60,000 px are patches run together in the public map, no letters (lab moveteach 14:14:50)
    def letter(s, i): return np.asarray(s.L[i]) if i < s.n0 else np.asarray(s.X[i - s.n0][0])
    def spot(s, i, j): return np.asarray(s.F[i][j]) if i < s.n0 else np.asarray(s.X[i - s.n0][1 + j])          # j 1, 2 = the two FAR bare spots; the near one holds some ink at its edge
    def ring(s, i, V): return (s.sd[i] > RIM) & (s.sd[i] <= 16) & ~s.bad[i] & (V > 0).all(0)
    def fine(s, i): V = s.letter(i); k = s.sd[i] <= 0; r = s.ring(i, V); return bool(k.sum() >= 250 and r.sum() >= 300 and (V[:, k] > 0).mean() > .98 and 4 <= top(V[:, r].mean(1)) <= 9 and any(s.good(i, j) for j in (1, 2)))
    def good(s, i, j): V = s.spot(i, j); r = s.ring(i, V); return bool(r.sum() >= 300 and (V[:, s.sd[i] <= RIM] > 0).mean() > .98 and 4 <= top(V[:, r].mean(1)) <= 9)
FL = (lambda a: a, lambda a: a[..., ::-1, :], lambda a: a[..., ::-1], lambda a: a[..., ::-1, ::-1])
class Maker:
    def __init__(s, bank=None): s.b = bank or Bank()
    def put(s, host, free, rng, i=None, at=None, tries=40, dl=0):
        b = s.b; h, w = host.shape[1:]; assert h >= N and w >= N
        for _ in range(tries):
            if i is None: u = np.bincount(b.mid, b.use, len(b.mid))[b.mid][b.ok]; m = np.flatnonzero(u == u.min()); k = b.ok[int(rng.choice(m))]          # every MARK as often as the others, however many cuts it has
            else: k = i
            j = [q for q in (1, 2) if b.good(k, q)]; j = j[int(rng.integers(len(j)))]; f = int(rng.integers(4)); sd = np.ascontiguousarray(FL[f](b.sd[k])); y, x = at if at else (int(rng.integers(h - N + 1)), int(rng.integers(w - N + 1))); Hc = host[:, y:y + N, x:x + N]; in_ = sd <= RIM; r = (sd > RIM) & (sd <= 16) & (Hc > 0).all(0) & free[y:y + N, x:x + N]
            if not free[y:y + N, x:x + N][sd <= 10].all() or r.sum() < 300 or not 4 <= top(Hc[:, r].mean(1)) <= 9: continue
            L, B = (np.ascontiguousarray(FL[f](v)) for v in (b.letter(k), b.spot(k, j))); q = [np.ascontiguousarray(FL[f](b.ring(k, v))) for v in (b.letter(k), b.spot(k, j))]; m = [smooth(v) for v in (L, B)]; t = [v.astype(np.float32) - n for v, n in zip((L, B), m)]; mh = smooth(Hc); dz = 1.55 + float(rng.uniform(-.15, .15)); rho = float(np.exp(rng.uniform(0, np.log(1.5)))); lay = slice(3, 13)
            st = lambda a, o: float(np.sqrt((a[lay][:, o] ** 2).mean())); tex = float(np.clip(rho * st(Hc - mh, r) / np.mean([st(a, o) for a, o in zip(t, q)]), .1, 1.5)); lv = Hc[:, r].astype(np.float32).mean(1); wt = np.interp(sd, (0, RIM), (1, 0)).astype(np.float32); out = []
            for v, n, a, o in zip((L, B), m, t, q): c = top(v[:, o].mean(1)) + .5; z = down(HX.squeeze(n, c, dz)[0] + tex * a, dl); z += (lv - z[:, o].mean(1))[:, None, None]; ok = (v > 0).all(0) & (Hc > 0).all(0); O = np.array(host); O[:, y:y + N, x:x + N] = np.where(ok & in_, np.clip(np.rint(Hc + wt * (np.maximum(knee(z), Hc * (z >= Hc)) - Hc)), 1, 255), Hc).astype(np.uint8); out.append(O)
            K = np.zeros((h, w), bool); K[y:y + N, x:x + N] = (sd <= 0) & (L > 0).all(0) & (B > 0).all(0) & (Hc > 0).all(0); S_ = np.full((h, w), 99., np.float32); S_[y:y + N, x:x + N] = sd; b.use[k] += 1
            return dict(ink=out[0], bare=out[1], K=K, sd=S_, letter=k, spot=j, turn=f, at=(y, x), dz=dz, tex=tex, rho=rho, place=str(b.place[k]), win=str(b.win[k]))
        return None
def hosts139(b, rng, away):
    """a stand-in for 0211 until the judge's list is out: a far bare spot of ANOTHER 0139 window, made like 0211 (setting C)"""
    while True:
        k = b.ok[int(rng.integers(len(b.ok)))]; j = int(rng.integers(1, 3))
        if b.win[k] != away and b.good(k, j): V = b.spot(k, j); c = top(V.mean((1, 2))) + .5; return np.pad(V, ((0, 0), (48, 48), (48, 48)), 'reflect') if False else HX.hostx(V, c, **SETC)[0]
def dozen(out, n=60):
    t = time.time(); M = Maker(); b = M.b; rng = np.random.default_rng(972300); R = []; print(len(b.ok), 'of', b.n, 'letters usable,', len(set(b.place[b.ok])), 'places,', len({w.split('_')[2] for w in b.win[b.ok]}), 'pieces'); H_ = []
    while len(R) < int(n):
        i = b.ok[int(rng.choice(np.flatnonzero(b.use[b.ok] == b.use[b.ok].min())))]; h = hosts139(b, rng, b.win[i]); r = M.put(h, (h > 0).all(0), rng, i=i, at=(0, 0), tries=4)
        if r: R.append(r); H_.append(h)
    np.savez(out, host=np.stack(H_), **{k: np.stack([r[k] for r in R]) for k in ('ink', 'bare', 'sd')}, place=np.array([r['place'] for r in R]), letter=np.array([r['letter'] for r in R]), tex=np.array([r['tex'] for r in R])); d = np.array([[(r['ink'][l].astype(float) - r['bare'][l])[r['K']].mean() for l in range(NL)] for r in R]); print('ink minus twin, grey, by layer', d.mean(0).round(1).tolist()); print('texture factor', np.percentile([r['tex'] for r in R], [10, 50, 90]).round(2).tolist(), f'| {time.time() - t:.0f} s, peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9:.2f} GB')
def test():
    ok = []; say = lambda n, v: (ok.append(bool(v)), print('PASS' if v else 'FAIL', n, flush=True)); M = Maker(); b = M.b; g = np.random.default_rng(3); i = b.ok[5]; h = hosts139(b, g, b.win[i]); h = np.pad(h, ((0, 0), (0, 128), (0, 128)), 'reflect'); fr = (h > 0).all(0); r = M.put(h, fr, np.random.default_rng(1), i=i); r2 = M.put(h, fr, np.random.default_rng(1), i=i); far = r['sd'] >= RIM
    say('outside the outline + 6 px both views are the host, byte for byte', np.array_equal(r['ink'][:, far], h[:, far]) and np.array_equal(r['bare'][:, far], h[:, far])); say('same draw, same crop', np.array_equal(r['ink'], r2['ink']) and np.array_equal(r['bare'], r2['bare'])); say('inside, letter and twin differ', (r['ink'] != r['bare'])[:, r['K']].mean() > .5)
    old = b.letter; b.letter = lambda k: b.spot(k, r['spot']); q = M.put(h, fr, np.random.default_rng(1), i=i); b.letter = old; say('a bare spot put in as the letter gives the twin itself: no step tells them apart', q['spot'] == r['spot'] and np.array_equal(q['ink'], q['bare']))
    a, c = look_pair(b.spot(i, 1), b.spot(i, 1)); say('look_pair: same input, same output; it is hostx itself', np.array_equal(a, c) and np.array_equal(a, HX.hostx(b.spot(i, 1), top(smooth(b.spot(i, 1)).mean((1, 2))) + .5, **SETC)[0])); fr2 = fr.copy(); fr2[:, 100:] = False; z = [M.put(h, fr2, np.random.default_rng(k)) for k in range(6)]; say('covered papyrus is never closed papyrus', all(v is None or not ((v['ink'] != h).any(0) & ~fr2).any() for v in z)); sys.exit(0 if all(ok) else 1)
if __name__ == '__main__': test() if sys.argv[1] == 'test' else dozen(*sys.argv[2:])

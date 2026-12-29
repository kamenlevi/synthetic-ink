"""lab ink0211 back2.py (the test page + the test page; = back.py 79e0a4ab with ONE change: the labels are moved onto the ink): can the back of 0139's sheets stand in for blank papyrus?
back.py test                      made-up sheets, no reader: is the outer face found, is the stack turned right, is foreign writing counted
back.py run START I N DEV         START 1A121 | 1B131; windows I::N; needs LOCK_BACK2.txt (the checker's PASS with this file's md5) -> out/BACK2_<start>_<window>.npz
back.py dry START DEV          the run's reader path on noise, no scan opened
back.py read                      the words, once -> out/READ_BACK.txt by redirect"""
import os, sys, json, hashlib
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ[v] = '1'
import numpy as np, cv2; cv2.setNumThreads(1)
H = 'LABS/ink0211'; DL = 'DISK/LAB_INK0211_back_dl'; Fd = 'LABS/first_painters/'; md5f = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest(); FACE = 8.7; NL = 17; OFF = 6; T = 256; START = ('1A121', '1B131')
def faces(p):
    """p (28,) mean brightness by layer (outer side first) -> peak, written face, outer face (both at half height), next sheet's written face on the outer side (or nan); None if the sheet can't be placed"""
    k = 8 + int(np.argmax(p[8:18])); lo_in = p[k:min(k + 8, 28)].min(); a = k - int(np.argmin(p[k:max(k - 11, -1):-1] if k - 11 >= 0 else p[k::-1])); lo_out = p[a]
    if a == 0 and k > 0 and p[0] >= p[1]: a = 0
    h = (p[k] + lo_out) / 2; j = next((l for l in range(k, a, -1) if p[l - 1] < h <= p[l]), None); g = (p[k] + lo_in) / 2; i = next((l for l in range(k, 27) if p[l] >= g > p[l + 1]), None)
    if j is None or i is None or p[k] - lo_out < .3 * (p[k] - lo_in): return None
    b = j - (p[j] - h) / (p[j] - p[j - 1]); w = i + (p[i] - g) / (p[i] - p[i + 1]); up = next((l for l in range(a, 0, -1) if p[l] < h <= p[l - 1]), None); nx = np.nan if up is None else up - (h - p[up]) / (p[up - 1] - p[up])
    return k, float(w), float(b), float(nx)
def back(V, P):
    """V (28, 1024, 1024) uint8, P papyrus -> B (17, 1024, 1024) the stack seen from behind, ok px, info per tile. Layer l' of B is depth b + FACE - l' of V: l' above FACE lies outside the sheet, below it the sheet itself."""
    n = V.shape[1] // T; Fm = np.full((n, n), np.nan); inf = []
    for i in range(n):
        for j in range(n):
            s = np.s_[i * T:(i + 1) * T, j * T:(j + 1) * T]; m = P[s]
            if m.sum() < .3 * T * T: continue
            p = np.array([V[l][s][m].mean() for l in range(28)]); q = faces(p)
            if q is None: inf.append((i, j, np.nan, np.nan, np.nan, 0)); continue
            k, w, b, nx = q; use = b - (NL - 1 - FACE) >= -.5 and b + FACE <= 27.5; Fm[i, j] = b if use else np.nan; inf.append((i, j, w, b, nx, int(use)))
    ok = np.kron(np.isfinite(Fm), np.ones((T, T), bool)); B = np.zeros((NL,) + V.shape[1:], np.uint8)
    if not ok.any(): return B, ok & P, np.array(inf, float).reshape(-1, 6)
    W = np.isfinite(Fm).astype(np.float32); D = cv2.resize(np.nan_to_num(Fm).astype(np.float32) * W, V.shape[:0:-1], interpolation=cv2.INTER_LINEAR) / np.maximum(cv2.resize(W, V.shape[:0:-1], interpolation=cv2.INTER_LINEAR), 1e-3)          # smooth from tile to tile, holes left out
    for l in range(NL):
        z = np.clip(D + FACE - l, 0, 27); a = np.floor(z).astype(int); f = z - a; a1 = np.minimum(a + 1, 27); B[l] = np.rint(np.take_along_axis(V, a[None], 0)[0] * (1 - f) + np.take_along_axis(V, a1[None], 0)[0] * f).astype(np.uint8)
    B[:, ~P] = 0; return B, ok & P, np.array(inf, float).reshape(-1, 6)
def clean(inf):
    """the judge's condition: only layers within HALF the spacing from the back face count as blank. (1024, 1024) index of the last clean layer in the reader's view. Next face not in sight: the spacing is at least the way to the stack's end, so half of that. A tile also takes its neighbours' smaller value, because the face is smoothed from tile to tile."""
    n = 1024 // T; A = np.full((n, n), 99.)
    for i, j, w, b, nx, u in inf:
        if u: A[int(i), int(j)] = FACE + (b - nx if np.isfinite(nx) else b + .5) / 2
    Q_ = np.pad(A, 1, constant_values=99.); A = np.min([Q_[a:a + n, c:c + n] for a in range(3) for c in range(3)], 0); return np.kron(np.clip(np.floor(A), 0, NL - 1), np.ones((T, T))).astype(int)
def fill(X, L):
    """layers beyond the last clean one repeat it; the same for the back, the front and the turned-round front, so all are read alike"""
    return np.where(np.arange(NL)[:, None, None] > L[None], np.take_along_axis(X, L[None], 0), X)
def foreign(inf):
    """share of the used tiles where half the way to the next sheet lies INSIDE the 17-layer view (writing of the turn outside could be in reach), and the median number of clean layers past the outer face"""
    u = inf[inf[:, 5] == 1]; gap = u[:, 3] - u[:, 4]; half = np.where(np.isfinite(gap), gap / 2, NL - 1 - FACE); return float((half < NL - 1 - FACE).mean()) if len(u) else np.nan, float(np.median(np.minimum(half, NL - 1 - FACE))) if len(u) else np.nan
def rows(X, m):
    """17-layer stack, px mask -> sheet contrast, texture / contrast, link between neighbouring layers at the face"""
    s = X[:, ::2, ::2][:, m[::2, ::2]].astype(np.float32); p = s.mean(1); k = 2 + int(p[2:13].argmax()); c = float(p[k] - p[k:min(k + 8, NL)].min()); return [c, float(np.subtract(*np.percentile(s[k], [75, 25])) / 1.349 / max(c, 1)), float(np.mean([np.corrcoef(s[l], s[l + 1])[0, 1] for l in range(k, min(k + 3, NL - 1))]))]
def level_shares(mf, mb, mt, bare, ok, mq=None):
    """maps front, back, turned-round front, back given a quarter turn -> level and share of bare front px above it, for each; same px everywhere"""
    q = bare & ok; o = []
    for m in (mb, mt, mb if mq is None else mq): l = np.quantile(m[q], .95); o += [float(l), float((mf[q] > l).mean())]
    return o + [int(q.sum())]
def test():
    g = np.random.default_rng(5); z = np.arange(28.); tex = np.stack([cv2.GaussianBlur(g.standard_normal((1024, 1024)).astype(np.float32), (0, 0), 3) for _ in range(28)]) * 40; P = np.ones((1024, 1024), bool); bad = 0
    for name, w, b, nx in (('usual', 15., 8.7, 0.), ('thin', 14.5, 10., 3.), ('no next sheet', 15.5, 9.5, None), ('outer face near the end', 12., 4.5, None)):
        sg = lambda x: 1 / (1 + np.exp(-x / .5)); p = 60 + 60 * sg(z - b) * sg(w - z) + (0 if nx is None else 45 * sg(nx - z)); V = np.clip(p[:, None, None] + tex, 1, 255).astype(np.uint8); V[int(round(w)) - 1, 500:520, 500:520] = 250; V[int(round(b)) + 1, 700:720, 700:720] = 250          # a spot under the written face, a spot under the outer face
        B, ok, inf = back(V, P); u = inf[:, 5] == 1; e = np.nanmedian(inf[:, 3]) - b; print(f'{name:24s} tiles used {int(u.sum())} of {len(inf)} | outer face {np.nanmedian(inf[:, 3]):.2f} (true {b}) | written face {np.nanmedian(inf[:, 2]):.2f} (true {w}) | next face {np.nanmedian(inf[:, 4]) if np.isfinite(inf[:, 4]).any() else np.nan:.2f} (true {nx})', end='')
        if u.any(): pb = B[:, ok].mean(1); h = (pb[2:11].max() + pb[9:].min()) / 2; c = next(l for l in range(5, 16) if pb[l] >= h > pb[l + 1]); lay = int(B[:, 705:715, 705:715].mean((1, 2)).argmax()); f = foreign(inf); print(f' | in the turned stack the face lies at {c + (pb[c] - h) / (pb[c] - pb[c + 1]):.2f} (aim {FACE}) | spot under the outer face at layer {lay} (aim {FACE + b - round(b) - 1:.1f}) | tiles with a foreign face in reach {f[0]:.2f}, clean layers {f[1]:.1f}'); bad += abs(e) > .35 or abs(c + (pb[c] - h) / (pb[c] - pb[c + 1]) - FACE) > .5 or abs(lay - (FACE + b - round(b) - 1)) > 1
        else: print(' | dropped, as it should be' if name.startswith('outer') else ' | DROPPED: WRONG'); bad += not name.startswith('outer')
    for gap in (3., 5., 7.):          # the checker's case: writing on the next sheet's face must change nothing
        sg = lambda x: 1 / (1 + np.exp(-x / .3)); b = 10.; p = 60 + 60 * sg(z - b) * sg(15. - z) + 60 * sg(b - gap - z); V = np.clip(p[:, None, None] + tex, 1, 255).astype(np.uint8); W_ = V.copy(); k = int(b - gap); W_[max(k - 1, 0):k + 1, 330:354, 330:354] = 250; R_ = [fill(back(v, P)[0], clean(back(v, P)[2])) for v in (V, W_)]; raw = np.abs(back(V, P)[0].astype(int) - back(W_, P)[0]).max(); df = np.abs(R_[0].astype(int) - R_[1])[:, 330:354, 330:354].max(); print(f'writing on the next face, gap {gap:.0f}: largest change without the fill {raw}, with it {df}; last clean layer {int(np.median(clean(back(V, P)[2])))}'); bad += df > 4
    r = np.random.default_rng(6); m = r.normal(0, 1, (400, 400)); q = np.ones((400, 400), bool); print('levels: same map', [round(x, 3) for x in level_shares(m, r.normal(0, 1, m.shape), r.normal(0, 1, m.shape), q, q)[1:4:2]], '(aim .05 .05) | back map 1 sd lower', round(level_shares(m, r.normal(-1, 1, m.shape), m, q, q)[1], 3), '(aim .26)'); a = r.normal(0, 1, (6, 40, 40)); print('quarter turn and back gives the same px:', bool((np.rot90(np.rot90(a, 1, (1, 2))[0], -1) == a[0]).all())); print('SELFTEST', 'OK' if not bad else f'FAILED {bad}')
def moved(t, w):
    """the public label moved onto the ink (up, left; lab ink139's own move for this window, else 9, 9); the strip that comes in is 100 = neither ink nor bare"""
    dy, dx = json.load(open('LABS/ink139/out/OFFSET_0139.json'))['windows'].get(w, {'move': (9, 9)})['move']; assert 0 <= dy <= 14 and 0 <= dx <= 14; o = np.full(t.shape, 100, t.dtype); o[:t.shape[0] - dy, :t.shape[1] - dx] = t[dy:, dx:]; return o
def locked(): t = open(f'{H}/LOCK_BACK2.txt').read(); assert 'the checker' in t and 'PASS' in t and md5f(os.path.abspath(__file__)) in t, 'REFUSED: no PASS on file'
def run(start, I, N, DEV, dry=False):
    dry or locked(); assert start in START; sys.path.insert(0, f'{H}/code'); import swap as S, dl_back; R2, px, a2, torch = S.Q.frozen(); D = R2.A.Data(f'{Fd}/data/cgen5/pack', 0); L = dl_back.windows(); n = S.net(start, px, a2, torch).to(DEV).eval(); cell = json.load(open(f'{Fd}/data/proxy4/SPLIT3.json'))['cells']; c = ((0, 0, 512), (448, 512, 1024)); assert not set(L) & (set(cell[S.STARTS[start][0]]['train']) | set(cell['0B']['test']))
    def mp(X, P):
        v = X[:, ::8, ::8][:, P[::8, ::8]]; a, m, b = np.percentile(v, [25, 50, 75]); M = np.empty((1024, 1024), np.float32); s = max(b - a, 1)
        with torch.no_grad():
            for y0, ya, yb in c:
                for x0, xa, xb in c: h = n.stem(torch.from_numpy(((X[:, y0:y0 + 576, x0:x0 + 576].astype(np.float32) - np.float32(m)) / np.float32(s))[None, None]).to(DEV)); M[ya:yb, xa:xb] = torch.sigmoid(n.body(h))[0].float().cpu().numpy()[ya - y0:yb - y0, xa - x0:xb - x0]
        return px.smooth(M)
    if dry: g = np.random.default_rng(9); X = np.clip(90 + 40 * g.standard_normal((17, 1024, 1024)), 1, 255).astype(np.uint8); q = np.ones((1024, 1024), bool); t = __import__('time').time(); r = level_shares(mp(X, q), mp(X[::-1].copy(), q), mp(X, q), q, q); print('dry run on noise, no scan opened: maps finite', bool(np.isfinite(r).all()), 'px', r[-1], f'{__import__("time").time() - t:.0f} s for 3 maps'); return
    for w in L[int(I)::int(N)]:
        o = f'{H}/out/BACK2_{start}_{w}.npz'
        if os.path.exists(o): continue
        V = np.load(f'{DL}/{w}.npy'); P = D.P(w) & (V > 0).any(0); t = moved(np.asarray(D.T(w)), w); bare = P & (cv2.distanceTransform((t < 64).astype(np.uint8), cv2.DIST_L2, 5) >= 8); X = V[OFF:OFF + NL]; B, ok, inf = back(V, P); q = bare & ok
        if q.sum() < 20000: np.savez(o, few=int(q.sum()), inf=inf); print(w, 'too few px', int(q.sum()), flush=True); continue
        L_ = clean(inf); B = fill(B, L_); r = level_shares(mp(fill(X, L_), P), mp(B, ok), mp(fill(X[::-1], L_), P), bare, ok, np.rot90(mp(np.rot90(B, 1, (1, 2)).copy(), np.rot90(ok)), -1)); np.savez(o, r=np.array(r), inf=inf, front=rows(X, q), back=rows(B, q), foreign=foreign(inf), left=[int(q.sum()), float(np.median(L_[ok]))]); print(w, 'done, px', int(q.sum()), 'last clean layer (median)', float(np.median(L_[ok])), flush=True)
def read():
    locked(); from scipy import stats; W = {}
    for s in START:
        import glob; f = sorted(glob.glob(f'{H}/out/BACK2_{s}_*.npz')); assert len(f) == 12, (s, len(f)); z = [np.load(x) for x in f]; k = [x for x in z if 'r' in x.files]; r = np.array([x['r'] for x in k]); ci = lambda v: (float(np.mean(v)), *(float(np.mean(v) + d * stats.t.ppf(.975, len(v) - 1) * np.std(v, ddof=1) / len(v) ** .5) for d in (-1, 1)))
        for nm, c in (('BACK', 1), ('BACK, QUARTER TURN', 5), ('TURNED-ROUND FRONT', 3)): m, a, b = ci(100 * r[:, c]); W[s, nm] = 'IN' if a >= 2.5 and b <= 10 else 'OUT' if a > 10 or b < 2.5 else 'OPEN'; print(f'{s} | bare front above the {nm} 5 % level: {m:.1f} % [{a:.1f}, {b:.1f}] | segments {len(k)} | each {np.round(100 * r[:, c], 1).tolist()}')
        print(s, 'papyrus, contrast / texture / link: front', np.mean([x['front'] for x in k], 0).round(2).tolist(), 'back', np.mean([x['back'] for x in k], 0).round(2).tolist(), '| tiles with a foreign face in reach', round(float(np.nanmean([x['foreign'][0] for x in k])), 2), '| last clean layer', [x['left'][1] for x in k], '| bare px', int(sum(x['left'][0] for x in k)))
    for nm in ('BACK', 'BACK, QUARTER TURN', 'TURNED-ROUND FRONT'): v = [W[s, nm] for s in START]; print('WORD', nm, 'CAN STAND IN' if v == ['IN', 'IN'] else "CAN'T" if 'OUT' in v else "CAN'T TELL")
if __name__ == '__main__': {'test': test, 'run': run, 'read': read, 'dry': lambda s, d: run(s, 0, 1, d, True)}[sys.argv[1]](*sys.argv[2:])

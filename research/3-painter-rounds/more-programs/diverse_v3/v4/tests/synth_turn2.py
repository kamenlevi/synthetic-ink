"""lab diverse v4/tests/synth_turn.py: which way of turning an outline keeps its shape? MADE-UP shapes only (no real letter, no donor): each shape is a formula f(x, y) > 0, so the outline can be drawn EXACTLY at the
turned angle (truth) and compared with what each resampling method makes of the unturned px mask. Families: ellipse; strokes (smooth union of 2-4 capsules, letter-like); blob (smooth random field);
fine (strokes + a fine edge ripple of 1.0 px at 4-6 px period: real detail that must survive); bite (strokes with a sharp round 3 px cut on the edge).
Methods: v2 = the painter's own (linear on the px mask, cut at .5); cub = cubic; sd = signed distance field, linear, cut at 0; w / x<s>x<n> = constrained smoothing (field()), linear / cubic, cut at 0; g<s> = Gaussian blur s px, then linear, cut at .5; c<s> = the same with cubic.
Reads per method: dsol = solidity(method) - solidity(truth) (diff2's px-centre hull statistic); dsol0 = solidity(method) - solidity(unturned); err = px that differ from the truth / truth's edge px; dA = area ratio - 1;
"""
import sys, json, hashlib, numpy as np, cv2
cv2.setNumThreads(2); N = int(sys.argv[1]) if len(sys.argv) > 1 else 300; S = 160; C0 = 79.5; Y0, X0 = np.mgrid[:S, :S].astype(np.float64)
def own(K):
    n, cc, st, _ = cv2.connectedComponentsWithStats(K.astype(np.uint8), connectivity=8); return cc == (1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))) if n > 2 else K.astype(bool)
def sol(K): ys, xs = np.nonzero(K); return float(len(ys) / max(cv2.contourArea(cv2.convexHull(np.stack([xs, ys], 1).astype(np.int32))), 1.0))
def edge(K): return int((K & ~cv2.erode(K.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)).sum())
def shape(r, fam):
    """-> f(x, y) in px about the tile centre; > 0 inside"""
    if fam == 'ellipse':
        a, b, t = r.uniform(12, 32), r.uniform(6, 14), r.uniform(0, np.pi); return lambda x, y: 1 - np.hypot((x * np.cos(t) + y * np.sin(t)) / a, (y * np.cos(t) - x * np.sin(t)) / b)
    if fam == 'blob':
        k = [(r.normal(0, 1), r.uniform(0, 2 * np.pi), r.uniform(.06, .22), r.uniform(0, 2 * np.pi)) for _ in range(8)]; R = r.uniform(16, 26)
        return lambda x, y: 1 - np.hypot(x, y) / R + .16 * sum(a * np.cos(w * (x * np.cos(d) + y * np.sin(d)) + p) for a, d, w, p in k)
    P = [r.uniform(-20, 20, 2)]; seg = []
    for _ in range(int(r.integers(2, 5))): q = P[int(r.integers(len(P)))]; d = r.uniform(0, 2 * np.pi); e = np.clip(q + r.uniform(16, 34) * np.array([np.cos(d), np.sin(d)]), -34, 34); seg.append((q, e, r.uniform(4, 8))); P.append(e)
    def base(x, y):
        o = 0.
        for q, e, w in seg:
            v = e - q; L = max(float(v @ v), 1e-6); u = np.clip(((x - q[0]) * v[0] + (y - q[1]) * v[1]) / L, 0, 1); o = o + np.exp(-(np.hypot(x - q[0] - u * v[0], y - q[1] - u * v[1]) - w) / 1.5)
        return 1.5 * np.log(np.maximum(o, 1e-300))          # smooth union of capsules, about a signed distance in px
    if fam == 'strokes': return base
    if fam == 'fine':
        k = [(r.uniform(0, 2 * np.pi), 2 * np.pi / r.uniform(4, 6), r.uniform(0, 2 * np.pi)) for _ in range(6)]; return lambda x, y: base(x, y) + 1.0 * np.sqrt(2 / 6) * sum(np.cos(w * (x * np.cos(d) + y * np.sin(d)) + p) for d, w, p in k)
    a = np.linspace(-45, 45, 361); gx, gy = np.meshgrid(a, a); K = base(gx, gy) > 0; ed = np.argwhere(K & ~cv2.erode(K.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)); y, x = ed[int(r.integers(len(ed)))]; cx, cy = a[x], a[y]
    f = lambda x, y: np.minimum(base(x, y), np.hypot(x - cx, y - cy) - 3.); f.whole = base; return f
def draw(f, th, s, c): 
    """the px mask of f turned by th deg and scaled by s about c = (x, y) in px, cv2's own sense (getRotationMatrix2D)"""
    A = cv2.getRotationMatrix2D(c, float(th), float(s)); I = cv2.invertAffineTransform(A); return f(I[0, 0] * X0 + I[0, 1] * Y0 + I[0, 2] - C0, I[1, 0] * X0 + I[1, 1] * Y0 + I[1, 2] - C0) > 0
def field(K, g, m):
    u = np.where(K, 1., -1.).astype(np.float32)
    for _ in range(m): u = cv2.GaussianBlur(u, (0, 0), g); u = np.where(K, np.maximum(u, 1e-6), np.minimum(u, -1e-6)).astype(np.float32)
    return u
def turn(K, A, how):
    W = lambda u, i: cv2.warpAffine(u.astype(np.float32), A, (S, S), flags=i); L, Q = cv2.INTER_LINEAR, cv2.INTER_CUBIC
    if how == 'v2': return W(K, L) >= .5
    if how == 'cub': return W(K, Q) >= .5
    if how == 'sd': d = cv2.distanceTransform((~K).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE) - cv2.distanceTransform(K.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE); return W(d + 1e3 * 0, L) + (W(np.ones((S, S)), L) < .5) * 99 <= 0
    if how[0] in 'wx':          # w<s>x<n> (linear) / x<s>x<n> (cubic): n rounds of (blur s px, then put every px back on its own side): the smoothest field that still gives K exactly at the px centres
        g, m = how[1:].split('x'); return cv2.warpAffine(field(K, float(g), int(m)), A, (S, S), flags=L if how[0] == 'w' else Q, borderValue=-1) > 0
    b = cv2.GaussianBlur(K.astype(np.float32), (0, 0), float(how[1:])); return W(b, L if how[0] == 'g' else Q) >= .5
HOW = ['v2', 'sd', 'g0.7', 'g0.85', 'g1.0', 'c1.0'] + [f'{a}{s}x{m}' for a in 'wx' for s in (.7, 1., 1.5, 2.) for m in (1, 3, 10, 30)]
if __name__ == '__main__':
    out = {}
    for fam in ('ellipse', 'strokes', 'blob', 'fine', 'bite'):
        r = np.random.default_rng([2112, len(fam), ord(fam[0])]); R = {h: [] for h in HOW}; n = 0; G = []
        while n < N:
            f = shape(r, fam); K = draw(f, 0, 1, (C0, C0)); th, s = float(r.uniform(-30, 30)), float(np.exp(r.uniform(-.1, .1)))
            if K.sum() < 120 or K[:14].any() or K[-14:].any() or K[:, :14].any() or K[:, -14:].any(): continue
            ys, xs = np.nonzero(K); c = (float(xs.mean()), float(ys.mean())); A = cv2.getRotationMatrix2D(c, th, s); T = draw(f, th, s, c); st, s0 = sol(own(T)), sol(own(K)); n += 1; row = [st - s0]
            if fam == 'bite': w = f.whole; K1, T1 = draw(w, 0, 1, (C0, C0)), draw(w, th, s, c); row.append(sol(own(T1)) - st)
            G.append(row)
            for h in HOW:
                q = turn(K, A, h); v = [sol(own(q)) - st, sol(own(q)) - s0, (q ^ T).sum() / edge(T), q.sum() / T.sum() - 1]
                if fam == 'bite': v.append(sol(own(turn(K1, A, h))) - sol(own(q)))
                R[h].append(v)
        G = np.array(G); print(f'{fam}: truth turned - unturned solidity {G[:, 0].mean():+.4f}' + (f'; true bite loss {G[:, 1].mean():.4f}' if fam == 'bite' else ''), flush=True); out[fam] = {}
        for h in HOW:
            v = np.array(R[h]); m = v.mean(0); se = v.std(0) / np.sqrt(N); out[fam][h] = dict(dsol=m[0], dsol_se=se[0], dsol0=m[1], err=m[2], dA=m[3], **(dict(kept=m[4] / G[:, 1].mean()) if fam == 'bite' else {}))
            print(f'  {h:6s} dsol {m[0]:+.4f} (se {se[0]:.4f})  vs unturned {m[1]:+.4f}  err {m[2]:.3f}  dA {m[3]:+.4f}' + (f'  bite kept {m[4] / G[:, 1].mean():.2f}' if fam == 'bite' else ''), flush=True)
    json.dump(dict(code=hashlib.md5(open(__file__, 'rb').read()).hexdigest(), n=N, res=out), open(__file__.replace('tests/synth_turn2.py', 'out/SYNTH_TURN2.json'), 'w'), indent=1)

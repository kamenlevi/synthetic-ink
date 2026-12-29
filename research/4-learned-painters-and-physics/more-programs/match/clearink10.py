"""clearink.py (lab match, for dv.py's dial Ci): the look of real clear ink. change = wf(sd) * s[l] * A(px) * SUM_X SUM_k g_X[l] h_X[|k|] X[l+k] * fF + wb * d[l] * fd
X = F1 (x - G1), F2 (G1 - G2), M (G2 - G4) of the host itself, k = -3..3 layers: the spot's OWN pattern, sharpened; nothing from another spot. A = more detail where the spot is smooth, less where it is rough (p); q = more of it across the direction the papyrus varies least in; r = the same between letters: a spot smoother than the side's usual bare spot (ref0, one a layer) gets more, a rougher one less; b = bright px get more of it (dark px stay as they are) (one number, or one a layer).
wf = detail's own edge curve from the outline K, per side in the table (wf_px, wf_w): it keeps growing to about 30 px inside, so thin strokes get little; edge_in (px, default 0) = how far K lies INSIDE the teacher's outline that the curve was measured from; wb = brightness's own edge curve (wb_px, wb_w) where the table has one, else w, the parent's edge curve. Layers are CT layers ('abs').
fF, fd: a letter's own factors, lognormal with mean 1 (spread F, d); z: the letter's own depth shift in layers, normal, applied to the profiles; b: the letter's own share of bright specks, normal (spread b), added to b. kd as in lab design5's module. sig: the px edges of the host's bands, 0 / 1 / 2 / 4 unless the table names others; lim: soft limit, in rms, on the largest px of host + detail, one a layer, 0 = off (version 10). One table a side, md5-checked."""
import numpy as np, cv2, json, hashlib
_T = {}; L = np.arange(17); SIG = (0, 1, 2, 4)
def table(path, md5):
    if (path, md5) not in _T:
        b = open(path, 'rb').read(); hashlib.md5(b).hexdigest() == md5 or (_ for _ in ()).throw(AssertionError('clearink: table md5')); t = json.loads(b); q = {k: np.asarray(t[k], np.float32) for k in ('g', 'h', 's', 'd', 'ref0', 'wf_px', 'wf_w')}
        (t['frame'] == 'abs' and t['train_half'] == dict(A='P4B', B='P4A')[t['side']] and q['g'].shape == (len(t.get('sig', SIG)) - 1, 17) and q['h'].shape == (len(q['g']), 3) and q['s'].shape == q['d'].shape == q['ref0'].shape == (17,) and len(q['wf_px']) == len(q['wf_w']) and (np.diff(q['wf_px']) > 0).all() and q['wf_w'][-1] == 0 and q['wf_px'][-1] <= 11 and all(np.isfinite(v).all() for v in q.values()) and ('wb_px' not in t or (len(t['wb_px']) == len(t['wb_w']) and (np.diff(t['wb_px']) > 0).all() and t['wb_w'][-1] == 0 and t['wb_px'][-1] <= 11 and np.isfinite(t['wb_w']).all()))) or (_ for _ in ()).throw(AssertionError('clearink: bad table')); _T[path, md5] = (t, q)
    return _T[path, md5]
G = lambda a, s: cv2.GaussianBlur(a, (0, 0), s, borderType=cv2.BORDER_REFLECT_101)
_k = lambda s: np.array([[1.]]) if s == 0 else cv2.getGaussianKernel(int(2 * np.ceil(3 * s) + 1), s)
sep = lambda a, sx, sy: cv2.sepFilter2D(a, -1, _k(sx), _k(sy), borderType=cv2.BORDER_REFLECT_101)
def signed(K):
    """distance to the edge, in minus out as in the parent's own curve (K px < 0). The crop's own border is not an edge (lab design5 00:39)"""
    K = np.asarray(K, bool); return cv2.distanceTransform((~K).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE) - cv2.distanceTransform(K.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
def look(x, wf, wb, q, p, dq, r_=0., b_=0., fF=1., fd=1., dz=0., sig=SIG, lim=None):
    """x (H, W, 17) float32 -> change (H, W, 17)"""
    ok = (x > 0).astype(np.float32); full = bool(ok.all()); B_ = (lambda a, z: G(a, z)) if full else (lambda a, z: G(a, z) / np.maximum(G(ok, z), .02)); bl = [x] + [B_(x, float(z)) for z in sig[1:]]; g2 = bl[list(sig).index(2)];          # empty px are left out of every blur (lab design5 23:52)
    g, h, d = q['g'] * q['s'], q['h'], q['d']; Y = np.zeros_like(x)
    for b, X in enumerate([bl[i] - bl[i + 1] for i in range(len(bl) - 1)]):
        X = X * ok; Z = X.copy()
        for k in (1, 2, 3): Z[..., k:] += h[b, k - 1] * X[..., :-k]; Z[..., :-k] += h[b, k - 1] * X[..., k:]
        Y += Z * (np.interp(L - dz, L, g[b], left=0, right=0).astype(np.float32) if dz else g[b])          # a letter's own depth shift, band by band
    Y *= ok; f = (x - g2) * ok; m = wf > 0; ref = np.sqrt((f[m] ** 2).mean(0) + 1e-3)
    if dq: J = [(cv2.Sobel(f, cv2.CV_32F, a, 1 - a, ksize=3)[m] ** 2).mean(0) for a in (1, 0)]; r = np.clip((J[0] / np.maximum(J[1], 1e-6)) ** (dq / 2), .25, 4); Y = Y + ((Y - sep(Y, 1.4, 0)) * (1 / np.sqrt(r) - 1) + (Y - sep(Y, 0, 1.4)) * (np.sqrt(r) - 1))
    if p: Y = Y * np.clip((ref / np.sqrt(B_(f * f, 3.) + 1e-3)) ** p, .2, 4.)
    if np.any(b_): Y = Y * (1 + np.asarray(b_, np.float32) * np.clip(f / ref, 0, 2.5))
    if r_: Y = Y * np.clip((q['ref0'] / ref) ** r_, .4, 2.5)
    if lim is not None and np.any(lim): u = f + Y; su = np.sqrt((u[m] ** 2).mean(0) + 1e-3); li = np.asarray(lim, np.float32); Y = np.where(li > 0, u / np.sqrt(1 + (u / (np.maximum(li, 1e-3) * su)) ** 2) - f, Y)          # soft limit on the largest px of host + detail
    if dz: d = np.interp(L - dz, L, d)
    return (wf[..., None] * Y * fF + wb[..., None] * np.asarray(d, np.float32) * fd) * ok
def paint(B, K, w, s, k, seed, tab, tab_md5):
    """dv.py's call -> the change, float64 (17, H, W); 0 where w = 0 and where the host is empty"""
    t, q = table(tab, tab_md5); sp = t.get('spread', {}); z = np.random.default_rng(seed).standard_normal(4); ln = lambda n, v: float(np.exp(sp.get(n, 0.) * v - .5 * sp.get(n, 0.) ** 2)); w = np.asarray(w, np.float32)
    ys, xs = np.nonzero(w > 0); y0, y1, x0, x1 = max(ys.min() - 16, 0), min(ys.max() + 17, B.shape[1]), max(xs.min() - 16, 0), min(xs.max() + 17, B.shape[2]); c = (slice(y0, y1), slice(x0, x1)); sd = signed(K) - float(t.get('edge_in', 0.)); on = w > 0; wf = np.interp(sd, q['wf_px'], q['wf_w']).astype(np.float32) * on; wb = np.interp(sd, t['wb_px'], t['wb_w']).astype(np.float32) * on if 'wb_px' in t else w
    x = np.moveaxis(np.asarray(B)[(slice(None),) + c], 0, -1).astype(np.float32); O = np.zeros(B.shape, np.float64); O[(slice(None),) + c] = np.moveaxis(look(x, wf[c], wb[c], q, t['p'], t['q'], t['r'], np.asarray(t['b'], np.float32) + sp.get('b', 0.) * z[3], ln('F', z[0]), ln('d', z[1]) * (1 + t.get('kd', 0.) * (k - 1)), sp.get('z', 0.) * z[2], t.get('sig', SIG), t.get('lim')), -1, 0); return O

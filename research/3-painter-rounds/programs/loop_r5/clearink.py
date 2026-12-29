"""clearink.py: the clear-ink look for dv.py's dial Ci (round 5, row r5ink). lab match's paint form (match/code/cpaint.py), one letter at a time:
change = w(edge) x (gF[l] x FINE(host) + gM[l] x MID(host) + d[l]);  FINE = x - blur 2 px, MID = blur 2 - blur 4. w = the parent's own edge curve. The host's own pattern is turned up, so the detail sits where the papyrus has it. Empty px are left out of the blurs, so no false rim appears beside them.
All values stand in ONE table per side (json, md5 in the dials; it must name its 'side' and 'train_half', mkver.py checks both): gF, gM, d = lists; frame 'abs' = index is the CT layer 0..16, 'rel' = index - s0 is the layer minus the letter's own depth s (E4). Optional: spread {F, M, d} = sd of a letter's own lognormal factor (mean 1); kd = how much brightness follows the drawn strength k (0 = not)."""
import numpy as np, cv2, json, hashlib
_T = {}
def table(path, md5):
    if (path, md5) not in _T:
        b = open(path, 'rb').read(); hashlib.md5(b).hexdigest() == md5 or (_ for _ in ()).throw(AssertionError('clearink: table md5')); t = json.loads(b); q = {k: np.asarray(t[k], float) for k in ('gF', 'gM', 'd')}
        (t['frame'] in ('abs', 'rel') and len({len(v) for v in q.values()}) == 1 and all(np.isfinite(v).all() for v in q.values())) or (_ for _ in ()).throw(AssertionError('clearink: bad table')); _T[path, md5] = (t, q)
    return _T[path, md5]
def paint(B, K, w, s, k, seed, tab, tab_md5):
    """B host tile (L, H, W); K outline; w edge weight (0 outside the reach); s the letter's depth; k its drawn strength; seed its own -> the change, float64, 0 where w = 0 and where the host is empty"""
    t, q = table(tab, tab_md5); O = np.zeros(B.shape, np.float64); sp = t.get('spread', {}); g = np.random.default_rng(seed).standard_normal(3); f = {n: float(np.exp(sp.get(n, 0.) * z - .5 * sp.get(n, 0.) ** 2)) for n, z in zip('FMd', g)}; f['d'] *= 1 + t.get('kd', 0.) * (k - 1)
    ys, xs = np.nonzero(w > 0); y0, y1, x0, x1 = max(ys.min() - 16, 0), min(ys.max() + 17, B.shape[1]), max(xs.min() - 16, 0), min(xs.max() + 17, B.shape[2]); W = w[y0:y1, x0:x1]; G = lambda a, z: cv2.GaussianBlur(a, (0, 0), z, borderType=cv2.BORDER_REFLECT_101)
    for z in range(B.shape[0]):
        i = z if t['frame'] == 'abs' else z - int(s) + int(t['s0'])
        if not 0 <= i < len(q['d']): continue
        x = np.asarray(B[z, y0:y1, x0:x1], np.float32); e = x > 0; a, b = (G(x, 2.), G(x, 4.)) if e.all() else (G(x, v) / np.maximum(G(e.astype(np.float32), v), 1e-6) for v in (2., 4.)); y = W * (q['gF'][i] * f['F'] * (x - a) + q['gM'][i] * f['M'] * (a - b) + q['d'][i] * f['d']); y[x == 0] = 0; O[z, y0:y1, x0:x1] = y
    return O

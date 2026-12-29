"""lab p4build step 3e: the PROXIMITY rule exactly as filed (PROXIMITY_RULE.md 0de18190; the test rules section 3). Meshes = <seg>-on-PLACE-2.4um.tifxyz (one frame).
Checks per segment first: grid shape / scale = level-0 canvas within 1 %; noise = median over 5 x 5 blocks of all-valid grid points of the RMS distance to the LSQ plane < 20 um;
half spacing = median over the segment's built windows of (first local minimum after the papyrus-mean peak, in increasing layer index - peak layer) x 9.362 um >= 40 um.
If any built segment fails, or a mesh is missing: FALLBACK (whole-segment split, to be re-filed), nothing else is run.
Then for every pair of built windows on different segments: d = min over Q(W) (grid points of the footprint, step 48 um) of the distance to P(W') (footprint densified x4, step 12 um), both directions, smaller kept.
Opposite halves with d <= 40 um: both dropped. Same half with d <= 40 um: fused into one place. Pairs with d <= 160 um listed. Reads BUILD.json; writes PROXIMITY.json. No letter, no count.
"""
import sys, os, json, hashlib, time, glob
import numpy as np, tifffile
from scipy.spatial import cKDTree
T9 = 'DISK/paris4_places'; HERE = os.path.dirname(os.path.abspath(__file__)); VS, V0, TAU = 9.362, 2.4, 40.0
def md5f(p): return hashlib.md5(open(p, 'rb').read()).hexdigest()
def log(*a): print(time.strftime('%T'), *a, flush=True)
def mesh(seg):
    d = glob.glob(f'{T9}/meshes/{seg}/mesh/{seg}-on-PLACE-2.4um.tifxyz')
    if len(d) != 1: return None
    d = d[0]; m = json.load(open(f'{d}/meta.json')); X = np.stack([tifffile.imread(f'{d}/{c}.tif').astype(np.float32) for c in 'xyz'], -1) * np.float32(V0)      # um
    ok = np.isfinite(X).all(-1) & (X > 0).all(-1)
    return dict(X=X, ok=ok, scale=m['scale'], md5={f: md5f(f'{d}/{f}') for f in ('meta.json', 'x.tif', 'y.tif', 'z.tif')})
def noise(M):
    X, ok = M['X'], M['ok']; h, w = (ok.shape[0] // 5) * 5, (ok.shape[1] // 5) * 5
    B = X[:h, :w].reshape(h // 5, 5, w // 5, 5, 3).transpose(0, 2, 1, 3, 4).reshape(-1, 25, 3); v = ok[:h, :w].reshape(h // 5, 5, w // 5, 5).all((1, 3)).ravel(); B = B[v]
    out = []
    for k in range(0, len(B), 20000):
        b = B[k:k + 20000].astype(np.float64); b = b - b.mean(1, keepdims=True); s = np.linalg.svd(b, compute_uv=False); out.append(s[:, -1] / 5.0)        # RMS to the plane = s_min / sqrt(25)
    return float(np.median(np.concatenate(out))), int(len(B))
def half_spacing(ws):
    hs = []
    for w in ws:
        p = np.array([np.nan if v is None else v for v in w['prof28']]); j0 = int(np.nanargmax(p)); jm = None
        for j in range(j0 + 1, 27):                                                                   # 'deep side' read as increasing layer index
            if p[j] < p[j - 1] and p[j] <= p[j + 1]: jm = j; break
        if jm is not None: hs.append((jm - j0) * VS)
    return (float(np.median(hs)) if hs else None), len(hs)
def footprint(M, w, dens):
    """mesh points (um) of window w's footprint; dens = 1: grid points; dens = 4: bilinear at 1/4 grid steps, all 4 corners valid"""
    sy, sx = M['scale'][1], M['scale'][0]; f = lambda c: ((c + .5) * VS / V0 - .5)
    gy0, gy1 = f(w['y0']) * sy, f(w['y0'] + 1023) * sy; gx0, gx1 = f(w['x0']) * sx, f(w['x0'] + 1023) * sx
    if dens == 1:
        ys, xs = np.arange(int(np.ceil(gy0)), int(np.floor(gy1)) + 1), np.arange(int(np.ceil(gx0)), int(np.floor(gx1)) + 1)
        ys, xs = ys[(ys >= 0) & (ys < M['ok'].shape[0])], xs[(xs >= 0) & (xs < M['ok'].shape[1])]; yy, xx = np.meshgrid(ys, xs, indexing='ij'); k = M['ok'][yy, xx]; return M['X'][yy[k], xx[k]]
    ys, xs = np.arange(gy0, gy1, 1 / dens), np.arange(gx0, gx1, 1 / dens); yy, xx = np.meshgrid(ys, xs, indexing='ij'); yy, xx = yy.ravel(), xx.ravel()
    a, b = np.floor(yy).astype(int), np.floor(xx).astype(int); H, W = M['ok'].shape; g = (a >= 0) & (b >= 0) & (a + 1 < H) & (b + 1 < W); a, b, yy, xx = a[g], b[g], yy[g], xx[g]
    k = M['ok'][a, b] & M['ok'][a + 1, b] & M['ok'][a, b + 1] & M['ok'][a + 1, b + 1]; a, b, fy, fx = a[k], b[k], (yy - a)[k][:, None], (xx - b)[k][:, None]; X = M['X']
    return X[a, b] * (1 - fy) * (1 - fx) + X[a + 1, b] * fy * (1 - fx) + X[a, b + 1] * (1 - fy) * fx + X[a + 1, b + 1] * fy * fx
def main():
    B = json.load(open(f'{HERE}/BUILD.json')); ws = B['windows']; segs = sorted({w['seg'] for w in ws}); J = dict(code=md5f(os.path.abspath(__file__)), build=md5f(f'{HERE}/BUILD.json'), tau_um=TAU, segments={}, pairs=[], dropped=[], fused=[])
    M = {}; fail = []
    for s in segs:
        m = mesh(s)
        if m is None: J['segments'][s] = dict(usable=False, why='mesh missing'); fail.append(s); continue
        zt = json.load(open(f'{T9}/meta/{s}/zattrs.json')); W0, H0 = zt['canvas_size']; sh = m['ok'].shape
        geo = abs(sh[0] / m['scale'][1] / H0 - 1) <= .01 and abs(sh[1] / m['scale'][0] / W0 - 1) <= .01
        nz, nb = noise(m); hs, nh = half_spacing([w for w in ws if w['seg'] == s])
        ok = bool(geo and nz < TAU / 2 and hs is not None and hs >= TAU)
        J['segments'][s] = dict(usable=ok, grid=list(sh), scale=m['scale'], canvas0=[H0, W0], geometry_ok=bool(geo), noise_um=nz, noise_blocks=nb, half_spacing_um=hs, half_spacing_windows=nh, mesh_md5=m['md5'])
        log(s, J['segments'][s] | dict(mesh_md5='...')); M[s] = m
        if not ok: fail.append(s)
    if fail:
        J['result'] = f'FALLBACK: whole-segment split to be re-filed (unusable: {fail})'; json.dump(J, open(f'{HERE}/PROXIMITY.json', 'w'), indent=1); log(J['result']); return
    Q = {w['win']: footprint(M[w['seg']], w, 1) for w in ws}; P = {}
    box = {n: (q.min(0) - 4 * TAU, q.max(0) + 4 * TAU) if len(q) else None for n, q in Q.items()}; J['no_mesh_points'] = sorted(n for n, q in Q.items() if not len(q))   # listed: not checkable
    def pt(n):
        if n not in P: w = [x for x in ws if x['win'] == n][0]; P[n] = cKDTree(footprint(M[w['seg']], w, 4))
        return P[n]
    for a in range(len(ws)):
        for b in range(a + 1, len(ws)):
            u, v = ws[a], ws[b]
            if u['seg'] == v['seg'] or box[u['win']] is None or box[v['win']] is None: continue
            (lo1, hi1), (lo2, hi2) = box[u['win']], box[v['win']]
            if (hi1 < lo2).any() or (hi2 < lo1).any(): continue
            d1 = pt(v['win']).query(Q[u['win']], distance_upper_bound=4 * TAU)[0].min(); d2 = pt(u['win']).query(Q[v['win']], distance_upper_bound=4 * TAU)[0].min(); d = float(min(d1, d2))
            if d <= 4 * TAU: J['pairs'].append(dict(a=u['win'], b=v['win'], half_a=u['half'], half_b=v['half'], d_um=d))
            if d <= TAU:
                if u['half'] != v['half']: J['dropped'] += [u['win'], v['win']]
                else: J['fused'].append([u['win'], v['win']])
            if len(P) > 24: P.clear()                                                                                          # memory
    J['dropped'] = sorted(set(J['dropped'])); J['result'] = 'RULE RUN'
    json.dump(J, open(f'{HERE}/PROXIMITY.json', 'w'), indent=1); log('PROXIMITY: pairs <= 4 tau', len(J['pairs']), 'dropped windows', len(J['dropped']), 'fusions', len(J['fused']), 'json', md5f(f'{HERE}/PROXIMITY.json'))
if __name__ == '__main__': main()

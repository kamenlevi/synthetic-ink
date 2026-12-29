"""lab scale (17 Dec 2026): where does 0211's ink sit on the painter lab's strength scale, and is 0211's papyrus more like 0139's or 0814's?
Report-only. CPU. Reads only the inputs of INPUTS.txt. Writes only into LABS/LAB_SCALE_0211.

THE MEASURE = the painter lab's (fit_dials2.py d20105c8 one(), diag_ct.py 4d307b2d lean(), px.py 67bb90da norm_stats()), re-implemented here line for line:
  X = (crop - window median) / window IQR; p = mean_K X - mean_N X per layer (17); s = q . p, q = lean(unit.npy)[0]; strength = mean(s_real - s_bare) over letters;
  95 % range = 2.5 / 97.5 percentiles of 400 redraws of places (rng 1621, 0139 first, then 0814: exactly V2.json's order).
  pub reproduces V2.json on the same FIT-half letters (control); o211 applies the same lines to 0211's released known-text pieces.


  scale.py pub  OUT_pub.npz  [--procs 2] [--limit N]
  scale.py o211 OUT_211.npz  [--limit N] [--renders PLACE_E,PLACE_F,PLACE_D,PLACE_Dm]
  scale.py report OUT_pub.npz OUT_211.npz RESULT_PREFIX
"""
import argparse, hashlib, json, os, sys, time
import numpy as np, cv2
from scipy import ndimage as ndi

ROOT = 'LABS/LAB_SCALE_0211'
CACHE = 'DISK/prizes_renders/the painter lab/dials/cache'
V2F = 'LABS/first_painters/data/teach/dials/V2.json'
X3 = 'DISK/prizes_renders/INK/x3'
LAB = 'LABS/OTHERWORK/out/b/labels'
MESH = {'PLACE_E': 'DATA/firstletters/data/winners/PHerc0211/segments/PLACE-PLACE_E-lines123-v9/mesh/PLACE-on-PLACE-9.362um.tifxyz',
        'PLACE_F': 'DATA/downloads/aranke_meshes_1202/clipped/PLACE_F-PLACE-manual-v1',
        'PLACE_D': 'DATA/downloads/aranke_meshes_1202/clipped/PLACE_Dm01st3-grown',
        'PLACE_Dm': 'DATA/downloads/aranke_meshes_1202/clipped/PLACE_Dm01st3-manual-v3'}
WANT = {  # INPUTS.txt md5s; every file is checked before use
    'letters': 'f3dc318831922e003cff9cf90be49b8e', 'unit': 'e86df84be059ccf3b7feed08273bd655', 'v2': '389b632c04c7b681a8009713cf0ca376',
    'lab_json': 'a4f43449c7033a3fee432b605175488c',
    'lab': {'PLACE_E': 'e5e293b3afb6e685d62e894f855f83a9', 'PLACE_F': '52629928f86c85091019bc339de4bcc1', 'PLACE_D': '7d9ed410b6aa0c6bae0119e2b3f86ba4', 'PLACE_Dm': '919fb7834d1a4c8af4249e0eadc48dce'},
    'render': {'PLACE_E': '1ce0b091c82c7ca40b09ea09aa60b2db', 'PLACE_F': 'aec223ba232c07a9b202753bd1ca4f27', 'PLACE_D': '13bdfa61fd5b6d634ae41ab253f1f4ed', 'PLACE_Dm': 'b38716bf7d4491c884cd19eef1c149ab'},
    'mesh': {'PLACE_E': ('8d1edb37', 'c5cfcdcd', 'a2a564a2'), 'PLACE_F': ('bdfd518f', '774a29ea', '0397e94f'), 'PLACE_D': ('4f51b208', 'cd92d421', '058df66c'), 'PLACE_Dm': ('aa4daa01', '0d7591d6', 'ef0dee79')}}
L0, L1 = 3, 20          # 0211 render layers 3..19 == public 6..22 (cg5.py a749a0a0, line 4)
SURF211 = 11            # 0211 render layer of the mesh surface (agree_d's valid = layer 11 > 0)
BANDS = ((0, 1), (1, 2), (2, 4), (4, 8), (8, 16))
SC = ('PHerc0139', 'PHerc0814')


def md5f(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()


def say(*a): print(time.strftime('%H:%M:%S'), *a, flush=True)


def lean(u):
    """diag_ct.lean()[0]: the ink's depth weights, unit length, float32"""
    w = np.asarray(u, float); return (w / np.sqrt((w ** 2).sum())).astype(np.float32)


def thick(K):
    """outline thickness 2 * area / perimeter (px): a stroke of width w gives ~w; a filled blob gives more"""
    c, _ = cv2.findContours(K.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE); P = sum(cv2.arcLength(x, True) for x in c); return float(2 * K.sum() / max(P, 1))


def blur2(a, s): return a if s == 0 else cv2.GaussianBlur(np.ascontiguousarray(a), (0, 0), s, borderType=cv2.BORDER_REFLECT)


def papstats(X, mask, q):
    """papyrus statistics of one normalised crop X (17,h,w) on the pixels 'mask' (h,w) -> dict of plain numbers (same code for every scroll)"""
    o = {}; Z = X[:, mask]                                                       # (17, n)
    o['layer_mean'] = Z.mean(1); o['layer_sd'] = Z.std(1)                         # depth profile of the papyrus itself, IQR units
    k = Z - Z.mean(1, keepdims=True); C = k @ k.T / max(Z.shape[1], 1); r = C / np.sqrt(np.outer(np.diag(C), np.diag(C)) + 1e-12)
    o['adj_corr'] = np.diag(r, 1)                                                 # 16: how much neighbouring layers move together
    m = np.tensordot(q, X, 1)                                                     # the ink-depth projection the strength uses
    v = m[mask]; o['m_sd'] = float(v.std()); o['m_skew'] = float(((v - v.mean()) ** 3).mean() / (v.std() ** 3 + 1e-12))
    B = [blur2(m, s) for s in (0, 1, 2, 4, 8, 16)]
    o['band_var'] = np.array([float((B[i] - B[i + 1])[mask].var()) for i in range(len(BANDS))])   # texture spectrum in 5 octaves (px)
    gx = cv2.Sobel(B[1], cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(B[1], cv2.CV_32F, 0, 1, ksize=3)
    o['aniso'] = float(np.log((gx[mask] ** 2).mean() / max((gy[mask] ** 2).mean(), 1e-12)))         # log(E_x / E_y) of 1-px gradients: fibre direction
    return o


# ------------------------------------------------------------------ public: the painter lab's cache, FIT half only
_G = {}
def _init(q):
    cv2.setNumThreads(1); _G['q'] = q


def _one(f):
    """fit_dials2.one() for 'real' and 'bare' (+ the papyrus statistics of the bare host and the outline sensitivity)"""
    q = _G['q']; z = dict(np.load(f'{CACHE}/{f}')); K, st = z['K'], z['st']; o = {}
    for k, X, s, N in (('real', z['V'], st[0], z['N']), ('bare', z['B'], st[1], z['Nh'])):
        X = (X.astype(np.float32) - np.float32(s[0])) / np.float32(s[1]); p = X[:, K].mean(1) - X[:, N].mean(1); o[k] = p; o[k + '_s'] = float(q @ p)
        for nm, Kx in (('er2', ndi.binary_erosion(K, iterations=2)), ('di2', ndi.binary_dilation(K, iterations=2)), ('di4', ndi.binary_dilation(K, iterations=4)), ('di6', ndi.binary_dilation(K, iterations=6))):          # outline sensitivity
            o[f'{k}_s_{nm}'] = float(q @ (X[:, Kx].mean(1) - X[:, N].mean(1))) if Kx.sum() >= 20 else np.nan
        # blob-like outlines (0211's reader masks are ~40 px thick): K widened by 8 / 16 px, a NEW ring 8-30 px from the widened K on free papyrus (report-only calibration)
        for wd in (8, 16, 24):
            Kw = ndi.binary_dilation(K, iterations=wd); sw = cv2.distanceTransform((~Kw).astype(np.uint8), cv2.DIST_L2, 5); Nw = z['free'] & ((z['V'] if k == 'real' else z['B'])[8] > 0) & (sw >= 8) & (sw <= 30)
            o[f'{k}_s_w{wd}'] = float(q @ (X[:, Kw].mean(1) - X[:, Nw].mean(1))) if Nw.sum() >= 200 else np.nan
            if k == 'real': o[f'thick_w{wd}'] = thick(Kw)
        if k == 'bare':
            mk = z['free'] & (z['B'][8] > 0); o['pap'] = papstats(X, mk, q); o['pap_n'] = int(mk.sum())
    o['st'] = np.asarray(st, float); o['Kpx'] = int(K.sum()); o['Npx'] = int(z['N'].sum()); o['thick'] = thick(K); o['thick_di4'] = thick(ndi.binary_dilation(K, iterations=4))
    return o


def pub(out, procs, limit):
    from multiprocessing import get_context
    for k, p in (('letters', f'{CACHE}/LETTERS.json'), ('unit', f'{CACHE}/unit.npy'), ('v2', V2F)): assert md5f(p) == WANT[k], f'REFUSED: {p} md5'
    J = json.load(open(f'{CACHE}/LETTERS.json'))['letters']; V2 = json.load(open(V2F)); ids = set(V2['made']['ids'])
    # fit_dials.halves(): seed 1512, per scroll, places permuted, k % 2 -> 0 FIT, 1 CHECK
    r = np.random.default_rng(1512); h = {}
    for s in SC: p = sorted({x['place'] for x in J if x['sc'] == s}); h |= {q_: k % 2 for k, q_ in enumerate(np.array(p)[r.permutation(len(p))].tolist())}
    F = [x for x in J if h[x['place']] == 0]
    assert {x['id'] for x in F} == ids and len(F) == V2['made']['letters'], 'REFUSED: FIT half is not V2.json\'s letter list'
    if limit: F = F[:limit]
    with open(f'{ROOT}/INPUTS_FILES_A.md5', 'w') as fo:
        for x in F: fo.write(f"{md5f(f'{CACHE}/' + x['f'])}  {CACHE}/{x['f']}\n")
    q = lean(np.load(f'{CACHE}/unit.npy')); say('pub: letters', len(F), '(FIT half only; CHECK half never opened)')
    with get_context('spawn').Pool(procs, _init, (q,)) as P: T = P.map(_one, [x['f'] for x in F], chunksize=16)
    A = dict(sc=np.array([x['sc'] for x in F]), place=np.array([x['place'] for x in F]), cls=np.array([x['cls'] for x in F]), half=np.array([int(x['f'][0]) for x in F]), fid=np.array([x['f'] for x in F]))
    for k in ('real', 'bare', 'st'): A[k] = np.array([t[k] for t in T])
    for k in ('real_s', 'bare_s', 'real_s_er2', 'real_s_di2', 'real_s_di4', 'real_s_di6', 'bare_s_er2', 'bare_s_di2', 'bare_s_di4', 'bare_s_di6', 'real_s_w8', 'bare_s_w8', 'real_s_w16', 'bare_s_w16', 'real_s_w24', 'bare_s_w24', 'thick_w8', 'thick_w16', 'thick_w24', 'Kpx', 'Npx', 'pap_n', 'thick', 'thick_di4'): A[k] = np.array([t[k] for t in T], float)
    for k in T[0]['pap']: A['pap_' + k] = np.array([t['pap'][k] for t in T])
    np.savez(out, **A, q=q); say('pub written', out)


# ------------------------------------------------------------------ 0211
def pitch(name):
    """voxels per render px along rows and along columns, from the tifxyz mesh (grid every 20 render px)"""
    import tifffile
    d = MESH[name]; a = []
    for c, w in zip('xyz', WANT['mesh'][name]): f = f'{d}/{c}.tif'; assert md5f(f).startswith(w), f'REFUSED: {f}'; a.append(tifffile.imread(f).astype(np.float64))
    a = np.stack(a, -1); ok = (a > 0).all(-1)
    dr = np.linalg.norm(a[1:] - a[:-1], axis=-1)[ok[1:] & ok[:-1]]; dc = np.linalg.norm(a[:, 1:] - a[:, :-1], axis=-1)[ok[:, 1:] & ok[:, :-1]]
    return float(np.median(dr) / 20), float(np.median(dc) / 20), a.shape[:2]


def load_render(name):
    import zarr
    R = f'{X3}/A_{name}/render.zarr'
    h = hashlib.md5()
    for p in sorted(os.path.relpath(os.path.join(dp, f), f'{R}/0') for dp, _, fs in os.walk(f'{R}/0') for f in fs if not f.startswith('.')):
        h.update(open(f'{R}/0/{p}', 'rb').read())
    assert h.hexdigest() == WANT['render'][name], f'REFUSED: render {name} md5cat {h.hexdigest()}'
    z = zarr.open(R, mode='r')['0']; V = np.asarray(z[L0:L1]); surf = np.asarray(z[SURF211]); return V, surf


def load_lab(name):
    f = f'{LAB}/A_{name}_lab.npz'; assert md5f(f) == WANT['lab'][name], f'REFUSED: {f}'; z = np.load(f); sh = tuple(int(v) for v in z['shape']); n = sh[0] * sh[1]
    return np.unpackbits(z['pos'])[:n].reshape(sh).astype(bool), np.unpackbits(z['neg'])[:n].reshape(sh).astype(bool)


def win_stats(V, pap, cy, cx):
    """px.norm_stats() for 0211: median / IQR of the 1024 x 1024 window's papyrus around (cy, cx), all 17 layers, every 8th px"""
    H, W = pap.shape; y0 = int(np.clip(cy - 512, 0, max(H - 1024, 0))); x0 = int(np.clip(cx - 512, 0, max(W - 1024, 0)))
    v = V[:, y0:y0 + 1024:8, x0:x0 + 1024:8][:, pap[y0:y0 + 1024:8, x0:x0 + 1024:8]]; a, m, b = np.percentile(v, [25, 50, 75]); return float(m), float(max(b - a, 1))


def rings(K, neg, possible, pos, variant):
    """N for outline K (all arrays of one crop): blank papyrus 8-30 px from K, by variant
    S strict  = px.allow_of analog: NEG, >= 8 px from any pixel with >= 1 reader, and >= 20 px from any >= 1-reader pixel lying > 6 px outside K
    M medium  = NEG, >= 8 px from any >= 1-reader pixel, >= 20 px from POS lying > 6 px outside K
    L loose   = NEG, >= 20 px from POS lying > 6 px outside K"""
    sd = cv2.distanceTransform((~K).astype(np.uint8), cv2.DIST_L2, 5) - cv2.distanceTransform(K.astype(np.uint8), cv2.DIST_L2, 5)
    ring = neg & (sd >= 8) & (sd <= 30)
    away = lambda t: ndi.distance_transform_edt(~(t & (sd > 6))) >= 20
    if variant == 'S': return ring & (ndi.distance_transform_edt(~possible) >= 8) & away(possible)
    if variant == 'M': return ring & (ndi.distance_transform_edt(~possible) >= 8) & away(pos)
    return ring & away(pos)


def o211(out, limit, renders, flagsf):
    assert md5f(f'{LAB}/LABELS_B.json') == WANT['lab_json']
    q = lean(np.load(f'{CACHE}/unit.npy')); assert md5f(f'{CACHE}/unit.npy') == WANT['unit']; rng = np.random.default_rng(1717); R = {}
    for name in renders:
        t0 = time.time(); pr, pc, msh = pitch(name); V, surf = load_render(name); pos, neg = load_lab(name); assert pos.shape == surf.shape
        # the checker 11:38, answer B: flags first (FLAGS_0211.json from flags_0211.py), only unflagged pieces; plus my stricter per-pixel exclusion (<= 8 vox of PLACE_H_ROW7 windows / LIST_070)
        ez = np.load(f'{ROOT}/out/EXCL_{name}.npz'); es = tuple(int(v) for v in ez['shape']); ex4 = np.unpackbits(ez['ex'])[:es[0] * es[1]].reshape(es).astype(bool)
        excl = np.repeat(np.repeat(ex4, 4, 0), 4, 1)[:pos.shape[0], :pos.shape[1]]; assert excl.shape == pos.shape and int(ez['stride']) == 4
        pap = (surf > 0) & ~excl                                               # papyrus = rendered surface (as READERWORK8's pap = layer 14 > 0), excluded papyrus removed
        possible = ((surf > 0) & ~neg) | excl                                   # >= 1 reader (POS + unsupervised), outside agree_d's valid, or excluded (unknown, kept away from)
        neg = neg & ~excl
        n, lab, st, cen = cv2.connectedComponentsWithStats(pos.astype(np.uint8), connectivity=8)
        keep = [i for i in range(1, n) if st[i, 4] >= 1000 and 107 <= st[i, 3] <= 430]; allk = list(keep)
        FLG = flagsf['flags']; assert all(f'{name}|{i}' in FLG for i in keep) and sum(1 for k in FLG if k.startswith(name + '|')) == len(keep), 'REFUSED: piece numbering differs from FLAGS'
        keep = [i for i in keep if not FLG[f'{name}|{i}']['drop'] and not excl[lab == i].any()]; say(name, 'pieces', len(allk), '-> unflagged and outside the pixel exclusion', len(keep))
        if limit: keep = keep[:limit]
        say(name, 'pitch rows / cols (vox per px) %.3f / %.3f' % (pr, pc), 'pieces', len(keep), 'render', V.shape)
        # bare hosts: positions whose shifted K lies on NEG >= 8 px from any >= 1-reader pixel
        hostok = neg & (ndi.distance_transform_edt(~possible) >= 8); hostok3 = pap & (ndi.distance_transform_edt(~pos) >= 20) & ~excl
        P = []
        for i in keep:
            x, y, w, hh, a = st[i]; m = 60; y0, x0 = max(y - m, 0), max(x - m, 0); y1, x1 = min(y + hh + m, pos.shape[0]), min(x + w + m, pos.shape[1])
            K = lab[y0:y1, x0:x1] == i; ws = win_stats(V, pap, (y0 + y1) // 2, (x0 + x1) // 2); X = (V[:, y0:y1, x0:x1].astype(np.float32) - np.float32(ws[0])) / np.float32(ws[1])
            OUTL = (('er2', ndi.binary_erosion(K, iterations=2)), ('er4', ndi.binary_erosion(K, iterations=4)), ('er8', ndi.binary_erosion(K, iterations=8)), ('di2', ndi.binary_dilation(K, iterations=2)))
            o = dict(render=name, piece=int(i), area=int(a), h=int(hh), w=int(w), y=int(y0), x=int(x0), cy=float(cen[i, 1]), cx=float(cen[i, 0]), st=ws, Kpx=int(K.sum()), thick=thick(K), Kpx_er={nm: int(Kx.sum()) for nm, Kx in OUTL})
            for vr in ('S', 'M', 'L'):
                N = rings(K, neg[y0:y1, x0:x1], possible[y0:y1, x0:x1], pos[y0:y1, x0:x1], vr); o[f'Npx_{vr}'] = int(N.sum())
                if N.sum() >= 200:
                    p = X[:, K].mean(1) - X[:, N].mean(1); o[f'real_{vr}'] = p; o[f'real_s_{vr}'] = float(q @ p)
                    for nm, Kx in OUTL:
                        o[f'real_s_{vr}_{nm}'] = float(q @ (X[:, Kx].mean(1) - X[:, N].mean(1))) if Kx.sum() >= 20 else np.nan
            # 4 bare hosts: same K, same rules, on NEG papyrus of the same render
            hs, tries = [], 0; Hh, Ww = y1 - y0, x1 - x0
            while len(hs) < 4 and tries < 900:
                tries += 1; hy = int(rng.integers(0, pos.shape[0] - Hh)); hx = int(rng.integers(0, pos.shape[1] - Ww)); stage = 1 if tries <= 300 else (2 if tries <= 600 else 3); strict = stage == 1
                # stage 1: K on NEG >= 8 px from any reader px; 2: K on NEG; 3: K on papyrus with no POS within 20 px (unsupervised px allowed: may hold faint ink, so bare can only rise)
                okm = hostok if stage == 1 else (neg if stage == 2 else hostok3)
                if not okm[hy:hy + Hh, hx:hx + Ww][K].all(): continue
                hsl = (slice(hy, hy + Hh), slice(hx, hx + Ww)); o2 = {}
                for vr in ('S', 'M', 'L'):
                    Nh = rings(K, neg[hsl], possible[hsl], pos[hsl], vr); o2[vr] = Nh
                if o2['L'].sum() < 200: continue
                wh = win_stats(V, pap, hy + Hh // 2, hx + Ww // 2); Xh = (V[(slice(None),) + hsl].astype(np.float32) - np.float32(wh[0])) / np.float32(wh[1]); e = dict(y=hy, x=hx, st=wh, strict=strict, stage=stage)
                for vr in ('S', 'M', 'L'):
                    if o2[vr].sum() >= 200:
                        p = Xh[:, K].mean(1) - Xh[:, o2[vr]].mean(1); e[f'bare_{vr}'] = p; e[f'bare_s_{vr}'] = float(q @ p)
                        for nm, Kx in OUTL:
                            e[f'bare_s_{vr}_{nm}'] = float(q @ (Xh[:, Kx].mean(1) - Xh[:, o2[vr]].mean(1))) if Kx.sum() >= 20 else np.nan
                # papyrus statistics on a 160 x 160 bare crop at the host's centre (same code as the public bare hosts), raw px and pitch-corrected
                cy_, cx_ = hy + Hh // 2, hx + Ww // 2; sy, sx = int(np.clip(cy_ - 80, 0, pos.shape[0] - 160)), int(np.clip(cx_ - 80, 0, pos.shape[1] - 160))
                Xc = (V[:, sy:sy + 160, sx:sx + 160].astype(np.float32) - np.float32(wh[0])) / np.float32(wh[1]); mk = hostok[sy:sy + 160, sx:sx + 160] & (ndi.distance_transform_edt(~pos[sy:sy + 160, sx:sx + 160]) >= 20)
                if mk.sum() >= 2000:
                    e['pap'] = papstats(Xc, mk, q); e['pap_n'] = int(mk.sum())
                    # pitch-corrected: resample so 1 px = 1 voxel in both directions (public windows: pitch taken as 1)
                    fy, fx = pr, pc; Xr = np.stack([cv2.resize(l, None, fx=fx, fy=fy, interpolation=cv2.INTER_LINEAR) for l in Xc]); mr = cv2.resize(mk.astype(np.uint8), (Xr.shape[2], Xr.shape[1]), interpolation=cv2.INTER_NEAREST).astype(bool)
                    e['pap_pc'] = papstats(Xr, mr, q)
                hs.append(e)
            o['hosts'] = hs; o['host_tries'] = tries; P.append(o)
        R[name] = dict(pitch=(pr, pc), mesh_grid=msh, pieces=P, shape=pos.shape, secs=time.time() - t0, pieces_all=len(allk), pieces_kept=len(keep), excl_share_of_papyrus=float(excl[surf > 0].mean()), flags_made=flagsf['made'], flags_code=flagsf['code']); say(name, 'done', len(P), 'pieces, %.0f s' % (time.time() - t0))
        del V, surf, pos, neg, lab
    np.save(out, np.array(R, dtype=object), allow_pickle=True); say('o211 written', out)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cmd', choices=['pub', 'o211']); ap.add_argument('out'); ap.add_argument('--procs', type=int, default=2); ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--renders', default='PLACE_E,PLACE_F,PLACE_D,PLACE_Dm'); ap.add_argument('--flags', default=f'{ROOT}/out/FLAGS_0211.json'); a = ap.parse_args(); cv2.setNumThreads(2)
    if a.cmd == 'pub': pub(a.out, a.procs, a.limit)
    else: o211(a.out, a.limit, a.renders.split(','), json.load(open(a.flags)))

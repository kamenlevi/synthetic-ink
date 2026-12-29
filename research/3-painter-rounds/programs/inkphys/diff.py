"""lab inkphys diff.py: fake vs real on P4A (the test rules, night plan Update 2 task (e).
Inputs: REAL crops (crops.py real: faint P4A letters, median t < 208) and FAKE crops (crops.py paint: lab diverse painter side A on P4A hosts).
Every crop is read in its OWN surface frame: s(x, y) = inkphys_dials.surface_map(crop) (same code for both), layers o = -3..+6 sampled per pixel at s + o.
(i)  per-letter handcrafted features -> RANKED table: effect size d = (mean_fake - mean_real) / sd_real and single-feature AUC (fake = 1) with a window-grouped bootstrap 95 % CI.
(ii) classifiers, out-of-fold over GroupKFold(5) by window/host: logistic + gradient boosting on the features, small CNN on the surface-aligned stack.
     Controls (same code): real-vs-real (two halves of the real windows; want AUC ~ .5) and planted (real windows half B with +PLANT grey at s+1 inside K; want high).
     Attribution: permutation importance (GBM), AUC per depth-feature group and per frequency-band group, CNN occlusion by depth layer / by region / by band removal.

CPU, nice >= 15, <= 4 threads."""
import os, sys, json, time, hashlib, argparse
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ[_v] = '4'
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, cv2
from scipy import ndimage as ndi
import inkphys_dials as IP
cv2.setNumThreads(4)
md5f = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest()
OS = np.arange(-3, 7)                 # depth offsets from the surface
BANDS = {'FINE': (0.7, 1.5), 'MID': (1.5, 4.0)}   # DoG sigmas (px)
DESCRIPTIVE_ONLY = ('bare_share_ring',)            # differs by construction (real bare = teacher t < 64; paint bare = > 3 px from the pair): never a classifier input

FRAME = os.environ.get('DIFF_FRAME', 'esurf')   # 'bare_fit': quadratic surface fitted on bare background pixels only (ink cannot move the frame); 'own': per-pixel surface of the crop

_EL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
def esurface(prof):
    """copy of efree.surface (labs/efree/efree.py L95-98): the layer of the steepest rise of a depth profile (smoothed over layers, sub-layer by a parabola)"""
    v = ndi.gaussian_filter1d(np.asarray(prof, float), 1.0); g = np.diff(v); k = int(np.clip(np.argmax(np.abs(g)), 1, len(g) - 2)); a, b, c = g[k - 1:k + 2]; den = a - 2 * b + c
    return k + .5 + (.5 * (a - c) / den if abs(den) > 1e-9 else 0.)

def align(X, K=None, bare=None):
    """crop (17, H, W) uint8 -> (stack (len(OS), H, W) float32 sampled at s + o per pixel, s map, median s)"""
    s, _ = IP.surface_map(X); fin = np.isfinite(s); align.fin = fin
    if FRAME == 'bare_fit':
        sd = IP.signed_distance(np.asarray(K, bool)); m = fin & np.asarray(bare, bool) & (sd >= 6) & (sd <= 40)
        if m.sum() < 150: return None, s, float('nan')
        yy, xx = np.nonzero(m); H, W = s.shape; u, v = (yy - H / 2) / H, (xx - W / 2) / W
        A = np.stack([np.ones_like(u), u, v, u * u, u * v, v * v], 1); c, *_ = np.linalg.lstsq(A, s[m], rcond=None)
        Y, Xg = np.mgrid[0:H, 0:W]; u, v = (Y - H / 2) / H, (Xg - W / 2) / W
        s = (c[0] + c[1] * u + c[2] * v + c[3] * u * u + c[4] * u * v + c[5] * v * v).astype(np.float32); zc = float(np.median(s[np.asarray(K, bool)]))
        align.resid = float(np.std(IP.surface_map(X)[0][m] - s[m]))
    elif FRAME == 'esurf':                               # the filed rows' frame: efree.surface (steepest |rise| of the reference profile, smoothed 1 layer, parabola) of FAR bare papyrus (>= 8 px from any non-bare px), flat; o grows with layer index
        sd = IP.signed_distance(np.asarray(K, bool)); far = cv2.erode(np.asarray(bare, np.uint8), _EL).astype(bool) & (sd >= 12)      # >= 12 px from own K for both sets (real's teacher halo / paint's 3 px guard then do not shape it)
        if far.sum() < 100: return None, s, float('nan')
        align.far = far; zc = esurface(X[:, far].mean(1)); s = np.full(s.shape, zc, np.float32); align.resid = 0.0; align.fin = np.ones_like(fin)
    elif FRAME == 'flat':                                # one layer per letter: median surface of the bare background (difftable / tr2 style: flat frame from NEAR)
        sd = IP.signed_distance(np.asarray(K, bool)); m = fin & np.asarray(bare, bool) & (sd >= 6) & (sd <= 40)
        if m.sum() < 150: return None, s, float('nan')
        zc = float(np.median(s[m])); s = np.full(s.shape, zc, np.float32); align.resid = 0.0
    else:
        zc = float(np.median(s[fin])) if fin.mean() > .05 else float('nan')
        if not np.isfinite(zc): return None, s, zc
        s = np.where(fin, s, zc); s = cv2.GaussianBlur(s.astype(np.float32), (0, 0), 4.0); align.resid = 0.0
    A = X.astype(np.float32); L = A.shape[0]; out = np.empty((len(OS),) + A.shape[1:], np.float32)
    for j, o in enumerate(OS):
        z = np.clip(s + o, 0, L - 1.001); i0 = np.floor(z).astype(int); f = z - i0
        out[j] = np.take_along_axis(A, i0[None], 0)[0] * (1 - f) + np.take_along_axis(A, (i0 + 1)[None], 0)[0] * f
    return out, s, zc

def dog(img, a, b): return cv2.GaussianBlur(img, (0, 0), a) - cv2.GaussianBlur(img, (0, 0), b)

def own_comp(K):
    """the largest 8-connected component (= dv.own_comp, TABLE v2.1's 'own component'); applied to real and fake alike (a painted glyph can have several pieces)"""
    nc, cc, st, _ = cv2.connectedComponentsWithStats(K.astype(np.uint8), connectivity=8)
    return cc == (1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))) if nc > 2 else K.astype(bool)

def feats(X, K, bare):
    K = own_comp(K)
    st, s, zc = align(X, K, bare)
    if st is None: return None, None
    K = K.astype(bool); sd = IP.signed_distance(K)       # > 0 outside
    bg = bare.astype(bool) & align.fin & (sd > 0)           # local background: bare papyrus with a surface, outside K
    ring = (sd >= 14) & (sd <= 28) & bg; halo = (sd >= 8) & (sd <= 20) & bg; deep = sd <= -2
    if ring.sum() < 150 or K.sum() < 50: return None, None
    f = {}
    for j, o in enumerate(OS):
        L = st[j]; rm = L[ring].mean()
        f[f'con_o{o:+d}'] = L[K].mean() - rm                      # ink contrast vs local bare ring, grey levels
        f[f'halo_o{o:+d}'] = L[halo].mean() - rm
        for b, (a, c) in BANDS.items():
            D = dog(L, a, c); f[f'{b}_in_o{o:+d}'] = np.log(D[K].std() + 1e-3); f[f'{b}_ratio_o{o:+d}'] = np.log((D[K].std() + 1e-3) / (D[ring].std() + 1e-3))
    far = getattr(align, 'far', None) if FRAME == 'esurf' else None
    if far is not None and far.sum() >= 100:
        near_rim = (sd > 3) & (sd <= 8)                         # geometric, all pixels, identical for real and fake (no bare-mask asymmetry)
        for j, o in enumerate(OS):
            L = st[j]; fm = L[far].mean(); f[f'kfar_o{o:+d}'] = float(np.log(L[K].mean() + 1e-3) - np.log(fm + 1e-3))          # the filed rows' log ratio, vs far bare papyrus
            f[f'rimfar_o{o:+d}'] = float(np.log(L[near_rim].mean() + 1e-3) - np.log(fm + 1e-3))     # rim 3-8 px vs far
    S = st[3:6].mean(0)                                              # o 0..+2
    rm = S[ring].mean(); dc = S[deep].mean() - rm if deep.sum() > 10 else S[K].mean() - rm
    for lo, hi in ((-6, -3), (-3, -1), (-1, 1), (1, 3), (3, 5), (5, 8), (8, 11), (11, 14), (14, 20)):
        m = (sd >= lo) & (sd < hi) & (bg | ((sd <= 14) & align.fin)); f[f'edge_{lo}_{hi}'] = (S[m].mean() - rm) if m.sum() > 5 else np.nan          # all pixels to 14 px (no bare-mask asymmetry)
    f['deep_con'] = dc
    f['edge_norm_1_3'] = f['edge_1_3'] / dc if abs(dc) > 1 else 0.0; f['edge_norm_8_11'] = f['edge_8_11'] / dc if abs(dc) > 1 else 0.0
    c = np.array([f[f'con_o{o:+d}'] for o in OS]); f['peak_con'] = c.max(); f['peak_o'] = float(OS[c.argmax()]); f['polarity_neg'] = float(f['con_o+1'] < 0)
    f['depth_width'] = float((c > c.max() / 2).sum()) if c.max() > 0 else 0.0
    vals = S[K]; f['in_sd'] = vals.std(); f['in_p90_p10'] = np.percentile(vals, 90) - np.percentile(vals, 10)
    f['bg_mean_o+1'] = st[4][ring].mean(); f['bg_sd_o+1'] = st[4][ring].std(); f['bg_mean_o-3'] = st[0][ring].mean()
    f['surf_median'] = zc; f['surf_relief_sd'] = float(np.nanstd(np.where(ring | K, s, np.nan))); f['surf_fit_resid'] = align.resid; f['bare_share_ring'] = ring.sum() / max(((sd >= 14) & (sd <= 28)).sum(), 1)
    a = K.sum(); per = (K ^ ndi.binary_erosion(K)).sum(); ys, xs = np.nonzero(K)
    f['area'] = float(a); f['stroke_w'] = 2.0 * a / max(per, 1); f['bbox_h'] = float(np.ptp(ys) + 1); f['bbox_w'] = float(np.ptp(xs) + 1)
    hull = cv2.convexHull(np.stack([xs, ys], 1).astype(np.int32)); f['solidity'] = a / max(cv2.contourArea(hull), 1.0)
    return f, st

def auc(y, p):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, p)) if len(set(y)) == 2 else float('nan')

def boot_ci(y, p, g, n=1000, seed=0):
    rng = np.random.default_rng(seed); ug = np.unique(g); idx = {u: np.nonzero(g == u)[0] for u in ug}; out = []
    for _ in range(n):
        ii = np.concatenate([idx[u] for u in rng.choice(ug, len(ug))])
        if len(set(y[ii])) == 2: out.append(auc(y[ii], p[ii]))
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]

def oof_tab(F, y, g, kind='gbm', seed=0, perm=False, names=None):
    from sklearn.model_selection import GroupKFold
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.inspection import permutation_importance
    p = np.zeros(len(y)); imp = []
    for tr, te in GroupKFold(5).split(F, y, g):
        m = HistGradientBoostingClassifier(max_iter=200, learning_rate=.05, max_leaf_nodes=15, random_state=seed) if kind == 'gbm' else make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), LogisticRegression(max_iter=2000))
        m.fit(F[tr], y[tr]); p[te] = m.predict_proba(F[te])[:, 1]
        if perm: imp.append(permutation_importance(m, F[te], y[te], scoring='roc_auc', n_repeats=5, random_state=seed).importances_mean)
    r = dict(auc=auc(y, p), ci=boot_ci(y, p, g))
    if perm: mi = np.mean(imp, 0); o = np.argsort(-mi); r['perm_top'] = [(names[i], round(float(mi[i]), 4)) for i in o[:25]]
    return r, p

# ---------------- CNN ----------------
def cnn_oof(S, y, g, epochs=12, seed=0, occl=False):
    import torch, torch.nn as nn
    from sklearn.model_selection import GroupKFold
    torch.set_num_threads(4); torch.manual_seed(seed)
    def net():
        def blk(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
        return nn.Sequential(blk(S.shape[1], 24), blk(24, 48), blk(48, 64), blk(64, 96), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(.3), nn.Linear(96, 1))
    p = np.zeros(len(y)); models = []
    for f_, (tr, te) in enumerate(GroupKFold(5).split(S, y, g)):
        m = net(); opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-3); lossf = nn.BCEWithLogitsLoss()
        Xt = torch.from_numpy(S[tr]); Yt = torch.from_numpy(y[tr].astype(np.float32)); rng = np.random.default_rng(seed + f_)
        for ep in range(epochs):
            m.train(); perm = rng.permutation(len(tr))
            for b in range(0, len(tr), 64):
                ii = perm[b:b + 64]; xb = Xt[ii]
                k = int(rng.integers(4)); xb = torch.rot90(xb, k, (2, 3))
                if rng.random() < .5: xb = torch.flip(xb, (3,))
                opt.zero_grad(); l = lossf(m(xb)[:, 0], Yt[ii]); l.backward(); opt.step()
        m.eval(); p[te] = predict(m, S[te]); models.append((m, te))
    r = dict(auc=auc(y, p), ci=boot_ci(y, p, g))
    return r, p, models

def predict(m, A):
    import torch
    with torch.no_grad(): return np.concatenate([torch.sigmoid(m(torch.from_numpy(A[b:b + 256]))[:, 0]).numpy() for b in range(0, len(A), 256)])

def cnn_attrib(models, S, y, g, Kall):
    """AUC of the trained fold models on their own test crops after (a) replacing one depth layer by its in-crop mean (b) removing a band (c) blanking a region to the ring level"""
    out = {}
    def run(fn):
        p = np.zeros(len(y))
        for m, te in models: p[te] = predict(m, fn(S[te].copy(), te))
        return round(auc(y, p), 4)
    out['base'] = run(lambda A, te: A)
    for j, o in enumerate(OS):
        def f(A, te, j=j): A[:, j] = A[:, j].mean((1, 2), keepdims=True); return A
        out[f'layer_o{o:+d}_flat'] = run(f)
    for b, (a, c) in {'FINE': (0.0, 1.5), 'MID': (1.5, 4.0), 'COARSE>4': (4.0, None)}.items():
        def f(A, te, a=a, c=c):
            for n in range(len(A)):
                for j in range(A.shape[1]):
                    L = A[n, j]; lo = cv2.GaussianBlur(L, (0, 0), c) if c else np.full_like(L, L.mean())
                    hi = cv2.GaussianBlur(L, (0, 0), a) if a > 0 else L
                    A[n, j] = L - (hi - lo)
            return A
        out[f'band_{b}_removed'] = run(f)
    sdall = None
    for name, (lo, hi) in {'inside_K': (-99, 0), 'edge_0_5': (0, 5), 'halo_5_20': (5, 20), 'far_20+': (20, 999)}.items():
        def f(A, te, lo=lo, hi=hi):
            for n, i in enumerate(te):
                sd = IP.signed_distance(Kall[i]); m = (sd >= lo) & (sd < hi); A[n][:, m] = A[n][:, (sd >= 14) & (sd <= 28)].mean(1, keepdims=True) if name != 'far_20+' else A[n][:, ~m].mean(1, keepdims=True)
            return A
        out[f'region_{name}_blanked'] = run(f)
    return out

def stack_in(st, K, bare):
    """CNN input: per-layer background-subtracted (bare ring mean), / 20 grey; float32"""
    sd = IP.signed_distance(K); ring = (sd >= 14) & (sd <= 28) & bare.astype(bool) & align.fin
    return ((st - st[:, ring].mean(1)[:, None, None]) / 20.0).astype(np.float32)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('real'); ap.add_argument('fake'); ap.add_argument('tag'); ap.add_argument('--cnn', type=int, default=1); ap.add_argument('--plant', type=float, default=8.0)
    ap.add_argument('--epochs', type=int, default=12); a = ap.parse_args(); t0 = time.time()
    R = {k: v for k, v in np.load(a.real).items()}; Fk = {k: v for k, v in np.load(a.fake).items()}
    def build(D, gname):
        rows, S, Ks, G = [], [], [], []
        for i in range(len(D['X'])):
            if (D['X'][i] == 0).all(0).any(): build.padded += 1; continue          # crop ran past its tile (paint hosts are 160 px): dropped on both sides (no zero-border cue)
            f, st = feats(D['X'][i], D['K'][i], D['bare'][i])
            if f is None: continue
            Ko = own_comp(D['K'][i]); rows.append(f); Ks.append(Ko); G.append(str(D[gname][i]))
            if build.cnn: S.append(stack_in(st, Ko, D['bare'][i]).astype(np.float16))
        return rows, (np.stack(S) if S else None), np.stack(Ks), np.array(G)
    build.cnn = a.cnn; build.padded = 0; rr, Sr, Kr, Gr = build(R, 'win'); pad_r = build.padded; build.padded = 0; rf, Sf, Kf, Gf = build(Fk, 'host'); pad_f = build.padded
    print(f'features: real {len(rr)}/{len(R["X"])} (padded {pad_r}), fake {len(rf)}/{len(Fk["X"])} (padded {pad_f}); {time.time() - t0:.0f} s', flush=True)
    names = [k for k in rr[0] if k not in DESCRIPTIVE_ONLY]; FR = np.array([[r[k] for k in names] for r in rr]); FF = np.array([[r[k] for k in names] for r in rf])
    out_frame = FRAME; out_desc = {k: [float(np.mean([r[k] for r in rr])), float(np.mean([r[k] for r in rf]))] for k in DESCRIPTIVE_ONLY}
    out = dict(padded_dropped=[pad_r, pad_f], frame=out_frame, descriptive_real_fake=out_desc, real=a.real, real_md5=md5f(a.real), fake=a.fake, fake_md5=md5f(a.fake), code_md5=md5f(__file__), dials_md5=md5f(IP.__file__), n_real=len(rr), n_fake=len(rf),
               n_real_groups=int(len(set(Gr))), n_fake_groups=int(len(set(Gf))), shared_groups=int(len(set(Gr) & set(Gf))))
    # ---- (i) ranked single-feature table
    y = np.r_[np.zeros(len(FR)), np.ones(len(FF))]; F = np.r_[FR, FF]; g = np.r_[np.char.add('r:', Gr), np.char.add('f:', Gf)] if out['shared_groups'] == 0 else np.r_[Gr, Gf]
    tab = []
    for j, n in enumerate(names):
        x = np.where(np.isfinite(F[:, j]), F[:, j], np.nanmedian(FR[:, j])); xr, xf = x[:len(FR)], x[len(FR):]
        sdr = xr.std() + 1e-9; d = (xf.mean() - xr.mean()) / sdr; A_ = auc(y, x)
        tab.append(dict(feat=n, real_mean=float(xr.mean()), real_sd=float(sdr), fake_mean=float(xf.mean()), d=float(d), auc=A_, sep=abs(A_ - .5), nan_share=[float(np.isnan(FR[:, j]).mean()), float(np.isnan(FF[:, j]).mean())]))
    tab.sort(key=lambda r: -r['sep'])
    for r in tab[:40]:
        j = names.index(r['feat']); x = np.where(np.isfinite(F[:, j]), F[:, j], np.nanmedian(FR[:, j])); r['ci'] = boot_ci(y, x, g, n=400)
    out['ranked'] = tab
    print('top features:', [(r['feat'], round(r['auc'], 3), round(r['d'], 2)) for r in tab[:12]], flush=True)
    # ---- (ii) classifiers on features
    out['feat_logit'], _ = oof_tab(F, y, g, 'logit'); out['feat_gbm'], pg = oof_tab(F, y, g, 'gbm', perm=True, names=names)
    print('feat logit', out['feat_logit'], 'gbm', {k: out['feat_gbm'][k] for k in ('auc', 'ci')}, flush=True)
    grp = {}
    for o in OS: grp[f'depth_o{o:+d}'] = [n for n in names if n.endswith(f'_o{o:+d}')]
    for b in BANDS: grp[f'band_{b}'] = [n for n in names if n.startswith(b)]
    grp['contrast_depth_profile'] = [n for n in names if n.startswith('con_') or n.startswith('kfar_')] + ['peak_con', 'peak_o', 'depth_width', 'polarity_neg']
    grp['edge_halo'] = [n for n in names if n.startswith('edge') or n.startswith('halo') or n.startswith('rimfar_')] + ['deep_con']
    grp['shape_size'] = ['area', 'stroke_w', 'bbox_h', 'bbox_w', 'solidity']
    grp['background_only'] = ['bg_mean_o+1', 'bg_sd_o+1', 'bg_mean_o-3', 'surf_median', 'surf_relief_sd']
    grp['in_letter_spread'] = ['in_sd', 'in_p90_p10']
    out['group_auc'] = {k: oof_tab(F[:, [names.index(n) for n in v]], y, g, 'gbm')[0] for k, v in grp.items() if v}
    print('group AUC', {k: round(v['auc'], 3) for k, v in out['group_auc'].items()}, flush=True)
    # ---- controls (features, same code)
    rng = np.random.default_rng(7); uw = np.unique(Gr); half = set(rng.choice(uw, len(uw) // 2, replace=False)); yc = np.array([1.0 if w in half else 0.0 for w in Gr])
    out['ctrl_real_vs_real_gbm'], _ = oof_tab(FR, yc, Gr, 'gbm')
    # planted: real crops of half-B windows get +PLANT grey on layers r+1 and r+2 of the analysis frame inside K (softened 1 px); features / stacks recomputed from the planted crop
    rowsP, SPl, yP, GP = [], [], [], []
    for i in range(len(R['X'])):
        X = R['X'][i]; K = R['K'][i].astype(bool); w = str(R['win'][i])
        if (X == 0).all(0).any(): continue
        if w in half:
            st0, s0, zc0 = align(X, K, R['bare'][i])
            if st0 is None: continue
            Xp = X.astype(np.float32); Kb = cv2.GaussianBlur(K.astype(np.float32), (0, 0), 1.0)
            for dz in (1, 2):
                z = np.clip(np.round(s0 + dz).astype(int), 0, X.shape[0] - 1)
                for l in range(X.shape[0]): Xp[l] += a.plant * Kb * (z == l)
            X = np.clip(np.round(Xp), 0, 255).astype(np.uint8)
        f0, st = feats(X, K, R['bare'][i])
        if f0 is None: continue
        rowsP.append([f0[k] for k in names]); yP.append(1.0 if w in half else 0.0); GP.append(w)
        if a.cnn: SPl.append(stack_in(st, own_comp(K), R['bare'][i]).astype(np.float16))
    yP, GP = np.array(yP), np.array(GP)
    FPl = np.array(rowsP); out['ctrl_planted_gbm'], _ = oof_tab(FPl, yP, GP, 'gbm')
    print('controls feat: real-vs-real', out['ctrl_real_vs_real_gbm'], 'planted', out['ctrl_planted_gbm'], flush=True)
    np.savez_compressed(f'{HERE}/out/DIFF_{a.tag}_feat.npz', names=np.array(names), FR=FR, FF=FF, Gr=Gr, Gf=Gf, p_gbm=pg)
    # ---- CNN
    if a.cnn:
        S = np.r_[Sr, Sf].astype(np.float32); Kall = np.r_[Kr, Kf]
        out['cnn'], pc, models = cnn_oof(S, y, g, epochs=a.epochs); print('cnn', out['cnn'], f'{time.time() - t0:.0f} s', flush=True)
        out['cnn_attrib'] = cnn_attrib(models, S, y, g, Kall); print('cnn attrib', out['cnn_attrib'], flush=True)
        out['cnn_ctrl_real_vs_real'], _, _ = cnn_oof(Sr.astype(np.float32), yc, Gr, epochs=a.epochs)
        out['cnn_ctrl_planted'], _, _ = cnn_oof(np.stack(SPl).astype(np.float32), yP, GP, epochs=a.epochs)
        print('cnn controls', out['cnn_ctrl_real_vs_real'], out['cnn_ctrl_planted'], flush=True)
    out['plant_grey'] = a.plant; out['secs'] = round(time.time() - t0)
    json.dump(out, open(f'{HERE}/out/DIFF_{a.tag}.json', 'w'), indent=1, default=float)
    print('done', f'{HERE}/out/DIFF_{a.tag}.json', md5f(f'{HERE}/out/DIFF_{a.tag}.json'), f'{time.time() - t0:.0f} s', flush=True)

if __name__ == '__main__': main()

"""lab inkphys diff2.py: fake vs real on P4A, v2 of the analysis after skeptic/SKEPTIC_DIFF.md (DO NOT POST of the side-A draft). Reuses diff.py's helpers (esurface, dog, own_comp, auc, boot_ci, oof_tab, cnn_oof).
Changes vs diff.py: (1) padded pixels are filled (per-layer mean of valid px) and masked, not dropped (no size selection); (2) OTHER ink (real: every other teacher component; paint: the pair's ink
outside the own component; both dilated 3 px, from crops.py) is excluded from every reference / edge / rim / halo region; (3) frame = per-window MEDIAN (pooled over the window's real and painted crops) of efree.surface of
far bare papyrus (the per-crop value scattered ~3 layers inside a window); (4) planted series +2 / +4 / +8 grey; (5) per-feature cluster-bootstrap z and a Bonferroni flag; (6) features that fail the
strong-vs-faint positive control are flagged; (7) --fill 1 (default): real crops get painted crops' fill masks (fill symmetric); --frame crop (default, chosen after both frames were run) or window. Regions: ring = 14-28 px & bare & clean; far = bare & clean eroded 8 px & >= 12 px from K; rim 3-8, edge bins, halo 8-20 = geometric & clean.
"""
import os, sys, json, time, hashlib, argparse
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ[_v] = '4'
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, cv2
from scipy import ndimage as ndi
import inkphys_dials as IP
import diff as D1
md5f = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest()
OS = D1.OS; BANDS = D1.BANDS; EL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
EDGES = ((-6, -3), (-3, -1), (-1, 1), (1, 3), (3, 5), (5, 8), (8, 11), (11, 14), (14, 20))

def prep(X, K, bare, other, valid):
    """-> filled crop (float32), own K, signed distance, masks dict"""
    Xf = X.astype(np.float32); v = valid.astype(bool)
    if not v.all(): Xf[:, ~v] = Xf[:, v].mean(1)[:, None]
    K = D1.own_comp(K); sd = IP.signed_distance(K); clean = v & ~other.astype(bool) & ~K
    b = bare.astype(bool) & clean
    far = cv2.erode(b.astype(np.uint8), EL).astype(bool) & (sd >= 12)
    return Xf, K, sd, dict(clean=clean, ring=(sd >= 14) & (sd <= 28) & b, far=far, rim=(sd > 3) & (sd <= 8) & clean, halo=(sd >= 8) & (sd <= 20) & clean)

def zc_crop(X, K, bare, other, valid):
    Xf, K, sd, M = prep(X, K, bare, other, valid)
    return D1.esurface(Xf[:, M['far']].mean(1)) if M['far'].sum() >= 100 else np.nan

def stack(Xf, zc):
    L = Xf.shape[0]; out = np.empty((len(OS),) + Xf.shape[1:], np.float32)
    for j, o in enumerate(OS):
        z = min(max(zc + o, 0), L - 1.001); i0 = int(np.floor(z)); f = z - i0; out[j] = Xf[i0] * (1 - f) + Xf[i0 + 1] * f
    return out

def feats(X, K, bare, other, valid, zc, zc_own):
    Xf, K, sd, M = prep(X, K, bare, other, valid)
    ring, far, rim, halo, clean = M['ring'], M['far'], M['rim'], M['halo'], M['clean']
    if ring.sum() < 150 or far.sum() < 100 or K.sum() < 50 or not np.isfinite(zc): return None
    st = stack(Xf, zc); f = {}
    for j, o in enumerate(OS):
        L = st[j]; rm = L[ring].mean(); fm = L[far].mean()
        f[f'kfar_o{o:+d}'] = float(np.log(L[K].mean() + 1e-3) - np.log(fm + 1e-3))
        f[f'con_o{o:+d}'] = float(L[K].mean() - rm)
        f[f'rimfar_o{o:+d}'] = float(np.log(L[rim].mean() + 1e-3) - np.log(fm + 1e-3)) if rim.sum() > 20 else np.nan
        f[f'halo_o{o:+d}'] = float(L[halo].mean() - rm) if halo.sum() > 20 else np.nan
        for b, (a, c) in BANDS.items():
            Dg = D1.dog(L, a, c); f[f'{b}_in_o{o:+d}'] = float(np.log(Dg[K].std() + 1e-3)); f[f'{b}_ratio_o{o:+d}'] = float(np.log((Dg[K].std() + 1e-3) / (Dg[ring].std() + 1e-3)))
    S = st[3:6].mean(0); rm = S[ring].mean()
    for lo, hi in EDGES:
        m = (sd >= lo) & (sd < hi) & (clean | K); f[f'edge_{lo}_{hi}'] = float(S[m].mean() - rm) if m.sum() > 5 else np.nan
    kf = np.array([f[f'kfar_o{o:+d}'] for o in OS]); f['kfar_peak_0_3'] = float(kf[3:7].max()); f['kfar_peak_o'] = float(OS[3 + kf[3:7].argmax()])
    c = np.array([f[f'con_o{o:+d}'] for o in OS]); f['peak_con'] = float(c.max()); f['polarity_neg'] = float(f['con_o+1'] < 0)
    vals = S[K]; f['in_sd'] = float(vals.std()); f['in_p90_p10'] = float(np.percentile(vals, 90) - np.percentile(vals, 10))
    f['bg_mean_o+1'] = float(st[4][ring].mean()); f['bg_sd_o+1'] = float(st[4][ring].std()); f['bg_mean_o-3'] = float(st[0][ring].mean()); f['far_mean_o+1'] = float(st[4][far].mean())
    f['surf_group'] = float(zc); f['surf_own_minus_group'] = float(zc_own - zc) if np.isfinite(zc_own) else np.nan
    a = K.sum(); per = (K ^ ndi.binary_erosion(K)).sum(); ys, xs = np.nonzero(K)
    f['area'] = float(a); f['stroke_w'] = 2.0 * a / max(per, 1); f['bbox_h'] = float(np.ptp(ys) + 1); f['bbox_w'] = float(np.ptp(xs) + 1)
    hull = cv2.convexHull(np.stack([xs, ys], 1).astype(np.int32)); f['solidity'] = float(a / max(cv2.contourArea(hull), 1.0))
    f['valid_share'] = float(valid.mean()); f['other_share_rim'] = float((other.astype(bool) & (sd > 3) & (sd <= 8)).sum() / max(((sd > 3) & (sd <= 8)).sum(), 1))
    return f

DESCRIPTIVE_ONLY = ('valid_share', 'other_share_rim', 'surf_own_minus_group', 'surf_group')     # frame values: bookkeeping, never classifier inputs
FRAME2 = 'window'     # differ by construction / bookkeeping: never classifier inputs

def load(p, gname):
    D = {k: v for k, v in np.load(p).items()}; D['g'] = D[gname].astype(str); return D

def zcs(D): return np.array([zc_crop(D['X'][i], D['K'][i], D['bare'][i], D['other'][i], D['valid'][i]) for i in range(len(D['X']))])

def featurise(D, plant=0.0, plant_groups=(), zg=None, plant_idx=None):
    n = len(D['X']); zo = D['zo']
    if zg is None: zg = {g: np.nanmedian(zo[D['g'] == g]) for g in np.unique(D['g'])}
    rows, keep = [], []
    for i in range(n):
        X = D['X'][i]
        if plant and ((plant_idx is not None and i in plant_idx) or (plant_idx is None and D['g'][i] in plant_groups)):
            Xp = X.astype(np.float32); Kb = cv2.GaussianBlur(D1.own_comp(D['K'][i]).astype(np.float32), (0, 0), 1.0); z = zo[i] if FRAME2 == 'crop' else zg[D['g'][i]]
            if not np.isfinite(z): continue
            for dz in (1, 2):
                l = int(round(z + dz))
                if 0 <= l < X.shape[0]: Xp[l] += plant * Kb
            X = np.clip(np.round(Xp), 0, 255).astype(np.uint8)
        f = feats(X, D['K'][i], D['bare'][i], D['other'][i], D['valid'][i], zo[i] if FRAME2 == 'crop' else zg[D['g'][i]], zo[i])
        if f is not None: rows.append(f); keep.append(i)
    return rows, np.array(keep)

def boot_z(FR, FF, gr, gf, n=400, seed=1):
    """cluster bootstrap (windows / hosts) SE of mean(fake) - mean(real), per feature"""
    rng = np.random.default_rng(seed); ur, uf = np.unique(gr), np.unique(gf); ir = {u: np.nonzero(gr == u)[0] for u in ur}; jf = {u: np.nonzero(gf == u)[0] for u in uf}; B = []
    for _ in range(n):
        a = np.concatenate([ir[u] for u in rng.choice(ur, len(ur))]); b = np.concatenate([jf[u] for u in rng.choice(uf, len(uf))]); B.append(np.nanmean(FF[b], 0) - np.nanmean(FR[a], 0))
    return np.nanstd(np.array(B), 0)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('real'); ap.add_argument('fake'); ap.add_argument('strong'); ap.add_argument('tag'); ap.add_argument('--cnn', type=int, default=0); ap.add_argument('--frame', default='crop', choices=['crop', 'window']); ap.add_argument('--fill', type=int, default=1); a = ap.parse_args(); t0 = time.time()
    global FRAME2; FRAME2 = a.frame          # crop (primary): efree.surface of each crop's own far bare papyrus (follows relief; passes the strong-vs-faint control); window: per-window median pooled over real + painted (sensitivity; fails the control)
    R, Fk, Sg = load(a.real, 'win'), load(a.fake, 'host'), load(a.strong, 'win')
    if a.fill:          # symmetric fill (skeptic SKEPTIC_DIFF2 item 5): every real / strong crop gets the validity mask of a random painted crop (seeded), drawn so that its own K (+3 px) stays valid
        rng = np.random.default_rng(5); VF = Fk['valid'].astype(bool); nimp = 0
        for D_ in (R, Sg):
            D_['valid'] = D_['valid'].copy()
            for i in range(len(D_['X'])):
                kd = ndi.binary_dilation(D_['K'][i].astype(bool), iterations=3)
                for _ in range(30):
                    v = VF[rng.integers(len(VF))]
                    if not (kd & ~v).any(): D_['valid'][i] = v; nimp += int(not v.all()); break
        print('fill masks imposed on real/strong crops (not all-valid):', nimp, flush=True)
    for D_ in (R, Fk, Sg): D_['zo'] = zcs(D_)
    G = np.r_[R['g'], Fk['g']]; ZO = np.r_[R['zo'], Fk['zo']]; ZG = {g: np.nanmedian(ZO[G == g]) for g in np.unique(G)}          # ONE frame per window, pooled over its real and painted crops
    zgs = {g: np.nanmedian(Sg['zo'][Sg['g'] == g]) for g in np.unique(Sg['g'])}; zgs = {g: ZG.get(g, v) for g, v in zgs.items()}
    rr, kr = featurise(R, zg=ZG); rf, kf = featurise(Fk, zg=ZG); rs, ks = featurise(Sg, zg=zgs)
    print(f'features: real {len(rr)}/{len(R["X"])}, fake {len(rf)}/{len(Fk["X"])}, strong {len(rs)}/{len(Sg["X"])}; {time.time() - t0:.0f} s', flush=True)
    names = [k for k in rr[0] if k not in DESCRIPTIVE_ONLY]; allk = list(rr[0])
    M = lambda rows, ks_: np.array([[r[k] for k in ks_] for r in rows])
    FR, FF, FS = M(rr, names), M(rf, names), M(rs, names); gr, gf = R['g'][kr], Fk['g'][kf]
    out = dict(frame=FRAME2, fill_imposed=a.fill, code_md5=md5f(__file__), diff_md5=md5f(D1.__file__), dials_md5=md5f(IP.__file__), real=a.real, real_md5=md5f(a.real), fake=a.fake, fake_md5=md5f(a.fake), strong=a.strong, strong_md5=md5f(a.strong),
               n_real=len(rr), n_fake=len(rf), n_strong=len(rs), n_real_groups=int(len(set(gr))), n_fake_groups=int(len(set(gf))), shared_groups=int(len(set(gr) & set(gf))),
               descriptive={k: [float(np.nanmean([r[k] for r in rr])), float(np.nanmean([r[k] for r in rf]))] for k in DESCRIPTIVE_ONLY})
    y = np.r_[np.zeros(len(FR)), np.ones(len(FF))]; F = np.r_[FR, FF]; g = np.r_[gr, gf]          # one group per WINDOW across both sets (paint hosts are bare parts of the same P4A windows): a window's real and painted letters fall in the same fold
    se = boot_z(FR, FF, gr, gf); NT = len(names); zcut = 3.55        # Bonferroni: two-sided .05 / ~110 tests
    tab = []
    for j, n_ in enumerate(names):
        xr, xf, xs = FR[:, j], FF[:, j], FS[:, j]; med = np.nanmedian(xr); x = np.where(np.isfinite(F[:, j]), F[:, j], med)
        dlt = np.nanmean(xf) - np.nanmean(xr); sdr = np.nanstd(xr) + 1e-12; A_ = D1.auc(y, x)
        pc = None
        if n_.startswith(('kfar_o+1', 'kfar_o+2', 'kfar_peak_0_3', 'con_o+1', 'con_o+2', 'peak_con', 'edge_-3_-1', 'edge_-6_-3')): pc = bool(np.nanmean(xs) > np.nanmean(xr))       # strength-like: strong letters must read higher
        tab.append(dict(feat=n_, real_mean=float(np.nanmean(xr)), real_sd=float(sdr), fake_mean=float(np.nanmean(xf)), strong_mean=float(np.nanmean(xs)), diff=float(dlt), se=float(se[j]), z=float(dlt / (se[j] + 1e-12)),
                        bonferroni=bool(abs(dlt / (se[j] + 1e-12)) > zcut), d=float(dlt / sdr), auc=A_, sep=abs(A_ - .5), posctrl_pass=pc, nan_share=[float(np.isnan(xr).mean()), float(np.isnan(xf).mean())]))
    tab.sort(key=lambda r: -abs(r['z'])); out['ranked'] = tab; out['n_tests'] = NT; out['z_bonferroni'] = zcut
    for r in tab[:30]: j = names.index(r['feat']); x = np.where(np.isfinite(F[:, j]), F[:, j], np.nanmedian(FR[:, j])); r['auc_ci'] = D1.boot_ci(y, x, g, n=400)
    print('top |z|:', [(r['feat'], round(r['z'], 1), round(r['d'], 2), r['bonferroni']) for r in tab[:14]], flush=True)
    out['feat_logit'], _ = D1.oof_tab(F, y, g, 'logit'); out['feat_gbm'], pg = D1.oof_tab(F, y, g, 'gbm', perm=True, names=names)
    print('feat logit', out['feat_logit'], 'gbm', {k: out['feat_gbm'][k] for k in ('auc', 'ci')}, flush=True)
    grp = {f'depth_o{o:+d}': [n_ for n_ in names if n_.endswith(f'_o{o:+d}')] for o in OS}
    grp.update({f'band_{b}': [n_ for n_ in names if n_.startswith(b)] for b in BANDS})
    grp['depth_profile_kfar'] = [n_ for n_ in names if n_.startswith('kfar_')]
    grp['contrast_vs_ring'] = [n_ for n_ in names if n_.startswith('con_')] + ['peak_con', 'polarity_neg']
    grp['edge'] = [n_ for n_ in names if n_.startswith('edge_')]; grp['rim_halo'] = [n_ for n_ in names if n_.startswith(('rimfar_', 'halo_'))]
    grp['shape_size'] = ['area', 'stroke_w', 'bbox_h', 'bbox_w', 'solidity']; grp['background_only'] = ['bg_mean_o+1', 'bg_sd_o+1', 'bg_mean_o-3', 'far_mean_o+1']
    grp['in_letter_spread'] = ['in_sd', 'in_p90_p10']; grp['all_but_shape'] = [n_ for n_ in names if n_ not in ('area', 'stroke_w', 'bbox_h', 'bbox_w', 'solidity')]
    out['group_auc'] = {k: D1.oof_tab(F[:, [names.index(n_) for n_ in v]], y, g, 'gbm')[0] for k, v in grp.items() if v}
    print('group AUC', {k: round(v['auc'], 3) for k, v in out['group_auc'].items()}, flush=True)
    rng = np.random.default_rng(7); uw = np.unique(R['g']); half = set(rng.choice(uw, len(uw) // 2, replace=False)); yc = np.array([1.0 if w in half else 0.0 for w in gr])
    out['ctrl_real_vs_real_windowhalves_gbm'], _ = D1.oof_tab(FR, yc, gr, 'gbm')          # secondary: labels per WINDOW (178 groups: noisy, window-level features can fit them)
    pidx = set(np.nonzero(np.random.default_rng(11).random(len(R['X'])) < .5)[0].tolist())          # MATCHED design: random half of the letters, inside every window (like real vs painted)
    yl = np.array([1.0 if i in pidx else 0.0 for i in kr]); out['ctrl_real_vs_real_gbm'], _ = D1.oof_tab(FR, yl, gr, 'gbm')
    out['ctrl_planted'] = {}
    for P in (2.0, 4.0, 8.0):
        rp, kp = featurise(R, plant=P, zg=ZG, plant_idx=pidx); FP = M(rp, names); gp = R['g'][kp]; yp = np.array([1.0 if i in pidx else 0.0 for i in kp])
        out['ctrl_planted'][str(P)] = D1.oof_tab(FP, yp, gp, 'gbm')[0]
    print('controls: real-vs-real (letter split)', out['ctrl_real_vs_real_gbm'], 'window halves', out['ctrl_real_vs_real_windowhalves_gbm'], 'planted', {k: round(v['auc'], 3) for k, v in out['ctrl_planted'].items()}, flush=True)
    if a.cnn:          # small CNN (diff.py's cnn_oof / cnn_attrib) on the frame-aligned stack o -3..+6, per-layer minus the bare clean ring mean, / 20 grey; same window groups; matched letter-split controls
        def stacks(D, idx, plant=0.0, pset=()):
            S, Ks = [], []
            for i in idx:
                X = D['X'][i]; z = D['zo'][i] if FRAME2 == 'crop' else ZG[D['g'][i]]
                if plant and i in pset:
                    Xp = X.astype(np.float32); Kb = cv2.GaussianBlur(D1.own_comp(D['K'][i]).astype(np.float32), (0, 0), 1.0)
                    for dz in (1, 2):
                        l = int(round(z + dz))
                        if 0 <= l < X.shape[0]: Xp[l] += plant * Kb
                    X = np.clip(np.round(Xp), 0, 255).astype(np.uint8)
                Xf, K, sd, Mk = prep(X, D['K'][i], D['bare'][i], D['other'][i], D['valid'][i]); st = stack(Xf, z)
                S.append(((st - st[:, Mk['ring']].mean(1)[:, None, None]) / 20.0).astype(np.float32)); Ks.append(K)
            return np.stack(S), np.stack(Ks)
        Sr, Kr_ = stacks(R, kr); Sf, Kf_ = stacks(Fk, kf); S = np.r_[Sr, Sf]; Kall = np.r_[Kr_, Kf_]
        out['cnn'], pc, models = D1.cnn_oof(S, y, g, epochs=15); print('cnn', out['cnn'], f'{time.time() - t0:.0f} s', flush=True)
        out['cnn_attrib'] = D1.cnn_attrib(models, S, y, g, Kall); print('cnn attrib', out['cnn_attrib'], flush=True); del S, models
        out['cnn_ctrl_real_vs_real'], _, _ = D1.cnn_oof(Sr, yl, gr, epochs=15); print('cnn rvr', out['cnn_ctrl_real_vs_real'], flush=True)
        Sp, _ = stacks(R, kr, plant=8.0, pset=pidx); out['cnn_ctrl_planted8'], _, _ = D1.cnn_oof(Sp, yl, gr, epochs=15); print('cnn planted8', out['cnn_ctrl_planted8'], flush=True)
    np.savez_compressed(f'{HERE}/out/DIFF2_{a.tag}_{FRAME2}' + ('_fill' if a.fill else '') + '_feat.npz', names=np.array(names), FR=FR, FF=FF, FS=FS, gr=gr, gf=gf, p_gbm=pg)
    tagx = ('_cnn' if a.cnn else '') + ('_fill' if a.fill else '')
    out['secs'] = round(time.time() - t0); json.dump(out, open(f'{HERE}/out/DIFF2_{a.tag}_{FRAME2}{tagx}.json', 'w'), indent=1, default=float)
    print('done', f'{HERE}/out/DIFF2_{a.tag}_{FRAME2}{tagx}.json', md5f(f'{HERE}/out/DIFF2_{a.tag}_{FRAME2}{tagx}.json'), f'{time.time() - t0:.0f} s', flush=True)

if __name__ == '__main__': main()

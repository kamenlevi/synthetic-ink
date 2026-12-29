"""THE STOP RULE for G (PF0_LEARNED_INK sec. 4 / 5, the test rules / (161)): INDISTINGUISHABLE AT THIS METER'S POWER, read with a FRESH critic (ink_critic's fixed recipe) trained and tested
WITHIN H by place folds. Lines (held-out paired correctness per letter, mean over seeds):
  NO PAINT     real (its own site) against unpainted NEAR 1;                     support S = M (K + 2 px), K shown
  G            real against G-painted NEAR 1 (fixed latents per letter);          S = M
  FLOOR NEAR   NEAR 2 against NEAR 1 (letters with a NEAR 2);                    S = M
  FLOOR RING   the letter's 8-20 px ring against NEAR 1's ring (ring ∩ ok, >= 20 px, lab realism2's ring as the critic's support, the checker 13:05); K shown
  IDENTITY     NEAR 1 rendered with Delta = 0 against NEAR 1: must be at chance, else STOP
The higher floor = the larger pooled point of FLOOR NEAR / FLOOR RING. 99 %, places resampled (20 000 draws, seed 59), joint draws for differences and the gap share.
WORDS (only if IDENTITY passes): METER BLIND if NO PAINT - floor's lower end is not > 0; INDISTINGUISHABLE AT THIS METER'S POWER if NOT BLIND and G - floor's lower end <= 0 and
  the gap closed (NO PAINT - G) / (NO PAINT - floor) >= .8 at the point; else NOT YET. Pooled over the halves decides; HALVES DISAGREE if a half reads NOT YET with its gap share < .5.
TAGS: LOCATION-SEEKING (G's mean rise inside K at s-1..s+1 exceeds R_W's at offsets -1, 0, +1 (asserted) by > .02); MODE COLLAPSE (G's OWN edit spread, sd of log G(NEAR 1) / NEAR 1,
  mean over s+1..s+4, under half of real's EXCESS spread sqrt(var log real / NEAR 2 - var log NEAR 1 / NEAR 2)); both forms printed (the checker 13:10)."""
import json, numpy as np, cv2, torch
import ink_critic as IC, ink_g as IG
def ring_of(K, ok=None, r0=8, r1=20):
    e = lambda r: cv2.dilate(K.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))).astype(bool); R = e(r1) & ~e(r0); return R if ok is None else R & ok
def gviews(g, D, dev, seed):
    """G-painted NEAR 1 for every letter, fixed latents; -> fake raw (n, L, C, C) float, A part, R part"""
    out, A_, R_ = [], [], []
    with torch.no_grad():
        for i in range(0, D.n, 64):
            idx = np.arange(i, min(D.n, i + 64)); b, (Dl, A, R, r) = IG.gen(g, D, idx, np.zeros(len(idx), int), seed + i, dev, parts=True)
            out.append(IG.render(b['host'], Dl).cpu().numpy()); A_.append(A.cpu().numpy()); R_.append(R.cpu().numpy())
    return np.concatenate(out), np.concatenate(A_), np.concatenate(R_)
def v_of(x, cz, lay): return (((np.log1p(np.asarray(x, np.float64)) - cz[:, :, None, None]) / .2) * lay[:, :, None, None]).astype(np.float32)
def half_lines(g, D, ring_ok, dev, seed, R=IC.RECIPE, seeds=None, log=print):
    """the five lines within H (one half). -> dict line -> per-letter correctness (nan if the letter lacks the line), plus the G views"""
    fake, A, Rr = gviews(g, D, dev, seed); vr = v_of(D.real, D.czr, D.layr); v1 = v_of(D.host[:, 0], D.czh[:, 0], D.layh[:, 0]); vg = v_of(fake, D.czh[:, 0], D.layh[:, 0])
    Kf = D.K.astype(np.float32); Mf = D.M.astype(np.float32); out = {}
    def run(tag, XA, XB, S, sel):
        i = np.flatnonzero(sel); c = np.full(D.n, np.nan)
        if len(set(D.place[i])) < R['folds']: log(f'  {tag}: too few places ({len(set(D.place[i]))})'); out[tag] = c; return
        r = IC.crossval(XA[i], XB[i], Kf[i], S[i], D.place[i], R, seeds); c[i] = np.nanmean(r['correct'], 1); out[tag] = c
        log(f'  {tag}: {len(i)} letters on {len(set(D.place[i]))} places, held-out acc {np.nanmean(c[i]):.3f}')
    allL = np.ones(D.n, bool); run('NO PAINT', vr, v1, Mf, allL); run('G', vr, vg, Mf, allL)
    two = D.nh >= 2; v2 = v_of(D.host[:, 1], D.czh[:, 1], D.layh[:, 1]) if two.any() else v1; run('FLOOR NEAR', v2, v1, Mf, two)
    rg = np.stack([ring_of(D.K[i], None if ring_ok is None else ring_ok[i]) for i in range(D.n)]); run('FLOOR RING', vr, v1, rg.astype(np.float32), rg.sum((1, 2)) >= 20)
    vi = v_of(np.asarray(IG.render(torch.from_numpy(D.host[:, 0]), torch.zeros_like(torch.from_numpy(D.host[:, 0])))), D.czh[:, 0], D.layh[:, 0]); run('IDENTITY', vi, v1, Mf, allL)
    return out, fake, A, Rr
def joint(cols, place, fn, nb=20000, seed=59, q=(.5, 99.5)):
    """cluster bootstrap by place: per-line letter means in each draw -> fn(dict of arrays) ; point, lo, hi"""
    u, gi = np.unique(place, return_inverse=True); rng = np.random.default_rng(seed); W = rng.multinomial(len(u), np.ones(len(u)) / len(u), nb).astype(np.float64); P, B = {}, {}
    for k, v in cols.items():
        v = np.asarray(v, float); f = np.isfinite(v); s = np.bincount(gi, np.where(f, v, 0), len(u)); c = np.bincount(gi, f.astype(float), len(u)); P[k] = s.sum() / max(c.sum(), 1); B[k] = (W @ s) / np.maximum(W @ c, 1e-9)
    pt = float(fn(P)); bb = fn(B); lo, hi = np.nanpercentile(bb, q) if np.isfinite(bb).any() else (np.nan, np.nan); return pt, float(lo), float(hi)
def words(C, place, tag=''):
    """C: line -> per-letter correctness (pooled or one half). -> dict of values and the word"""
    o = {k: joint({'x': C[k]}, place, lambda m: m['x']) for k in C}; fl = 'FLOOR RING' if o['FLOOR RING'][0] >= o['FLOOR NEAR'][0] else 'FLOOR NEAR'
    pair = lambda a, b: joint({'d': np.where(np.isfinite(C[a]) & np.isfinite(C[b]), C[a] - C[b], np.nan)}, place, lambda m: m['d'])
    npf = pair('NO PAINT', fl); gf = pair('G', fl); share = joint({'n': C['NO PAINT'], 'g': C['G'], 'f': C[fl]}, place, lambda m: (m['n'] - m['g']) / np.where(np.abs(m['n'] - m['f']) < 1e-9, np.nan, m['n'] - m['f']))
    idl = o['IDENTITY']; ident = idl[1] <= .5 <= idl[2]; blind = not npf[1] > 0
    w = 'STOP: IDENTITY NOT AT CHANCE' if not ident else 'METER BLIND' if blind else ('INDISTINGUISHABLE AT THIS METER\'S POWER' if gf[1] <= 0 and share[0] >= .8 else 'NOT YET')
    return dict(lines=o, floor=fl, nopaint_minus_floor=npf, g_minus_floor=gf, gap_share=share, identity_ok=ident, blind=blind, word=w)
def fmt(name, t): return f'{name}: {t[0]:.4f} [{t[1]:.4f}, {t[2]:.4f}]'
def rise(x, ref, K, lay):
    """per letter and layer: log(mean_K x / mean_K ref)"""
    Kf = K[:, None].astype(np.float64); a = (x * Kf).sum((2, 3)) / Kf.sum((2, 3)); b = (ref * Kf).sum((2, 3)) / Kf.sum((2, 3)); return np.where(lay > 0, np.log(np.maximum(a, 1e-6) / np.maximum(b, 1e-6)), np.nan)
def height10(B, SIG=2.):
    """train3arms4.height's per-px rule (L10), on the crop's own layers s-1..s+8: each layer smoothed SIG px; the steepest change across layers on the side where the crop is darker outside
    (top 3 steps weighted); the map smoothed SIG px once more. Layer units of the crop."""
    ZZ = np.arange(float(len(B))); hs = np.stack([cv2.GaussianBlur(np.asarray(x, np.float32), (0, 0), SIG) for x in B]); gr = np.diff(hs, axis=0); G = np.clip(gr if hs[:3].mean() < hs[-3:].mean() else -gr, 0, None)
    G = G * (G >= np.partition(G, -3, axis=0)[-3]); z = (G * (ZZ[:-1, None, None] + .5)).sum(0) / G.sum(0).clip(1e-6); return cv2.GaussianBlur(z.astype(np.float32), (0, 0), SIG)
def checks(D, fake, A, Rr, rw_ref, g):
    """LOCATION-SEEKING, MODE COLLAPSE and WHAT G LEARNED (all on H, beside the words)"""
    o = {}; two = D.nh >= 2; Kf = D.K[:, None].astype(np.float64); mu = (D.host[:, 0] * D.M[:, None]).sum((2, 3)) / np.maximum(D.M.sum((1, 2))[:, None], 1)
    gr = (((fake - D.host[:, 0]) * Kf).sum((2, 3)) / Kf.sum((2, 3))) / np.maximum((D.host[:, 0] * Kf).sum((2, 3)) / Kf.sum((2, 3)), 1e-6); gr = np.where(D.layh[:, 0] > 0, gr, np.nan)
    offs, rwv = rw_ref; offs = [int(x) for x in offs]; assert all(x in offs for x in (-1, 0, 1)), 'R_W must carry offsets -1, 0, +1'; rw3 = [float(rwv[offs.index(x)]) for x in (-1, 0, 1)]
    o['g_rise_per_layer'] = np.nanmean(gr, 0).round(4).tolist(); o['loc_g_s-1..s+1'] = float(np.nanmean(o['g_rise_per_layer'][:3])); o['loc_rw_s-1..s+1'] = float(np.mean(rw3)); o['rw_s-1,s,s+1'] = rw3
    o['LOCATION_SEEKING'] = bool(o['loc_g_s-1..s+1'] - o['loc_rw_s-1..s+1'] > .02)
    if two.any():
        lay2 = D.layr[two] * D.layh[two, 0] * D.layh[two, 1]
        lr = rise(D.real[two], D.host[two, 1], D.K[two], lay2); ln = rise(D.host[two, 0], D.host[two, 1], D.K[two], lay2); lg2 = rise(fake[two], D.host[two, 1], D.K[two], lay2)
        le = rise(fake[two], D.host[two, 0], D.K[two], lay2)      # G's OWN edit spread (the checker 13:10 (1)): log G(NEAR 1) / NEAR 1
        sr, sn, se, sg2 = np.nanstd(lr, 0), np.nanstd(ln, 0), np.nanstd(le, 0), np.nanstd(lg2, 0); ex = np.sqrt(np.maximum(sr ** 2 - sn ** 2, 0))
        o['spread_real_over_NEAR2_per_layer'] = sr.round(4).tolist(); o['spread_NEAR1_over_NEAR2_per_layer'] = sn.round(4).tolist(); o['spread_real_EXCESS_per_layer'] = ex.round(4).tolist()
        o['spread_G_own_edit_per_layer'] = se.round(4).tolist(); o['spread_G_over_NEAR2_per_layer (old form, beside)'] = sg2.round(4).tolist()
        o['spread_ratio_s+1..s+4'] = float(se[2:6].mean() / max(ex[2:6].mean(), 1e-9)); o['spread_ratio_old_form'] = float(sg2[2:6].mean() / max(sr[2:6].mean(), 1e-9))
        o['MODE_COLLAPSE'] = bool(o['spread_ratio_s+1..s+4'] < .5)
    M = D.M; core = np.stack([cv2.erode(k.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) for k in D.K]); edge = D.K & ~core; marg = M & ~D.K; rel = Rr / np.maximum(mu[:, :, None, None], 1)
    reg = lambda X, m: float(np.abs(X).transpose(1, 0, 2, 3)[:, m].mean()) if m.any() else float('nan')
    o['R_size_by_layer'] = [round(float(np.abs(rel[:, l][M].mean())), 4) for l in range(IG.L)]; o['R_size_core_edge_margin'] = [round(reg(rel, core), 4), round(reg(rel, edge), 4), round(reg(rel, marg), 4)]
    bnd = lambda x: (x - cv2.GaussianBlur(x, (0, 0), 1.2), cv2.GaussianBlur(x, (0, 0), 1.2) - cv2.GaussianBlur(x, (0, 0), 3.31), cv2.GaussianBlur(x, (0, 0), 3.31))
    en = np.zeros(3)
    for i in range(min(D.n, 200)):
        for l in range(IG.L):
            for j, b in enumerate(bnd(rel[i, l].astype(np.float32))): en[j] += float((b[M[i]] ** 2).sum())
    o['R_band_share_fine_middle_coarse'] = (en / max(en.sum(), 1e-12)).round(3).tolist()
    l2 = 3; sdg = [float(((fake[i, l2] - D.host[i, 0, l2]) / max(mu[i, l2], 1))[core[i]].std()) for i in range(D.n) if core[i].sum() > 10]
    if two.any():
        ex = [(float(((D.real[i, l2] - D.host[i, 0, l2]) / max(mu[i, l2], 1))[core[i]].std()), float(((D.host[i, 1, l2] - D.host[i, 0, l2]) / max(mu[i, l2], 1))[core[i]].std())) for i in np.flatnonzero(two) if core[i].sum() > 10]
        a, b = np.mean([x[0] ** 2 for x in ex]), np.mean([x[1] ** 2 for x in ex]); o['patchiness_s+2_real_excess_sd'] = float(np.sqrt(max(a - b, 0)))
    o['patchiness_s+2_g_sd'] = float(np.mean(sdg)) if sdg else float('nan')
    hz = [height10(D.host[i, 0]) for i in range(D.n)]; rr = rel[:, 2:6].mean(1)      # the lead 13:20 (report-only): does R follow the host's per-px surface height?
    cc = lambda x, y: float(np.corrcoef(x, y)[0, 1]) if len(x) > 10 and x.std() > 0 and y.std() > 0 else np.nan
    own = [cc(rr[i][M[i]], hz[i][M[i]]) for i in range(D.n)]; sh = [cc(rr[i][M[i]], hz[(i + 1) % D.n][M[i]]) for i in range(D.n)]
    o['surface_corr_R_s+1..s+4_vs_own_host_h'] = float(np.nanmean(own)); o['surface_corr_shuffled_host_control'] = float(np.nanmean(sh)); o['surface_corr_letters'] = int(np.isfinite(own).sum())
    o['p'] = [round(float(x), 4) for x in g.p]; o['edge_d-2..+8'] = [round(float(x), 3) for x in g.edge()]; o['gate'] = float(g.gate); o['sigma_k'] = float(torch.exp(g.lsk))
    return o

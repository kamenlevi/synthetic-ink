"""cgen checks on HELD-OUT public windows (segments in SPLIT_CGEN val; never trained on) + DRY 0211 apply. Called via cgen.py check / dry0211.
(1) identity: s = 0 on blank papyrus: per-layer mean / sd and band power (DoG bands ~ power spectrum) inside M vs outside M, gen vs real.
(2) ink: per-layer mean of (x - lowpass fill) over the component px K, per strength bin: generated (real context, real mask, real s) vs real
    held-out; and generated on BLANK held-out papyrus (letter mask, s = bin's median teacher) vs real. Segment-block bootstrap CIs.
(3) REPORT-ONLY (not a gate): small from-scratch CNN real vs generated crop (17 layers + M), 2-fold by held-out segment, AUC + segment bootstrap.
(4) memorisation: NN L2 of 8x8x17 residual patches at the M interior: generated -> training vs held-out real -> training.
No accuracy on synthetic ink is computed; argus3 is not used."""
import os, sys, json, time
import numpy as np, cv2
from scipy import ndimage as ndi
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cgen
from cgen import NL, S
BANDS = [(0, .7), (.7, 1.5), (1.5, 3), (3, 6)]
def blur(x, s): return x if s == 0 else np.stack([cv2.GaussianBlur(l, (0, 0), s) for l in x])
def band_energy(x, m):
    x = x.astype(np.float32); out = []
    for a, b in BANDS:
        d = blur(x, a) - blur(x, b); out.append(float((d[:, m] ** 2).mean()) if m.any() else np.nan)
    return np.array(out)
def segboot(seg, f, nb=1000, seed=0):
    """seg: array of segment ids per item; f(idx) -> scalar. Returns (point, lo, hi)."""
    us = np.unique(seg); rng = np.random.default_rng(seed); by = {u: np.nonzero(seg == u)[0] for u in us}; v = []
    for _ in range(nb):
        pick = rng.choice(us, len(us)); idx = np.concatenate([by[u] for u in pick]); v.append(f(idx))
    v = np.array(v, float); v = v[np.isfinite(v)]
    return [float(f(np.arange(len(seg)))), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
def auc(y, p):
    from scipy.stats import rankdata
    y = np.asarray(y); r = rankdata(p); n1 = y.sum(); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else np.nan
def collect(V, G, n_neg, seed=5):
    pos, neg = [], []
    for ci in range(len(V.comps)):
        rng = np.random.default_rng([seed, ci]); s = cgen.sample_pos(V, rng, r=6, comp=ci, augment=False)
        if s is None: continue
        x, K, M, st, meta = s; meta['seg'] = V.meta['segs'][meta['win']]
        g, F = cgen.generate(G, x, M, K, st, seed=10_000 + ci); pos.append((x, g, F, K, M, meta))
    for i in range(n_neg):
        rng = np.random.default_rng([seed, 99, i]); s = None
        while s is None: s = cgen.sample_neg(V, rng, r=6, augment=False)
        x, K, M, st, meta = s; meta['seg'] = V.meta['segs'][meta['win']]
        g, F = cgen.generate(G, x, M, K, 0.0, seed=20_000 + i); neg.append((x, g, F, K, M, meta))
    return pos, neg
def prof(x, F, K): return (x.astype(np.float32) - F)[:, K].mean(1)
def check(a):
    import torch
    t0 = time.time(); os.makedirs(a.out, exist_ok=True); torch.set_num_threads(6)
    V = cgen.Pack(a.val); P = cgen.Pack(a.pack); assert not set(P.meta['segs']) & set(V.meta['segs'])
    G = cgen.load_G(a.ckpt); pos, neg = collect(V, G, a.n); R = dict(ckpt=a.ckpt, ckpt_md5=cgen.md5f(a.ckpt), n_pos=len(pos), n_neg=len(neg))
    print('collected', len(pos), len(neg), f'{time.time() - t0:.0f}s', flush=True)
    # ---------------- (1) identity on blank, s = 0
    sg = np.array([m[5]['seg'] for m in neg]); rows = []
    for x, g, F, K, M, meta in neg:
        Mi = ndi.binary_erosion(M, iterations=3); O = ~ndi.binary_dilation(M, iterations=3)
        xf, gf = x.astype(np.float32), g.astype(np.float32)
        rows.append(dict(dmean_gen=gf[:, Mi].mean(1) - xf[:, O].mean(1), dmean_real=xf[:, Mi].mean(1) - xf[:, O].mean(1),
                         sd_gen=gf[:, Mi].std(1), sd_real=xf[:, Mi].std(1), sd_out=xf[:, O].std(1),
                         be_gen=band_energy(g, Mi), be_real=band_energy(x, Mi), be_out=band_energy(x, O)))
    A = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    I = dict(per_layer=dict(dmean_gen=A['dmean_gen'].mean(0).round(2).tolist(), dmean_real=A['dmean_real'].mean(0).round(2).tolist(),
                            sd_in_gen=A['sd_gen'].mean(0).round(2).tolist(), sd_in_real=A['sd_real'].mean(0).round(2).tolist(), sd_out=A['sd_out'].mean(0).round(2).tolist()))
    I['dmean_gen_minus_real_ci'] = segboot(sg, lambda i: float((A['dmean_gen'][i] - A['dmean_real'][i]).mean()))
    I['abs_dmean_gen_ci'] = segboot(sg, lambda i: float(np.abs(A['dmean_gen'][i].mean(0)).mean()))
    I['sd_ratio_gen_real_ci'] = segboot(sg, lambda i: float(A['sd_gen'][i].mean() / A['sd_real'][i].mean()))
    I['sd_ratio_gen_in_out_ci'] = segboot(sg, lambda i: float(A['sd_gen'][i].mean() / A['sd_out'][i].mean()))
    for b in range(len(BANDS)):
        I[f'band{BANDS[b]}_gen_over_real_ci'] = segboot(sg, lambda i: float(A['be_gen'][i, b].mean() / A['be_real'][i, b].mean()))
        I[f'band{BANDS[b]}_gen_in_over_out_ci'] = segboot(sg, lambda i: float(A['be_gen'][i, b].mean() / A['be_out'][i, b].mean()))
        I[f'band{BANDS[b]}_real_in_over_out_ci'] = segboot(sg, lambda i: float(A['be_real'][i, b].mean() / A['be_out'][i, b].mean()))
    R['check1_identity'] = I; print('check1 done', flush=True)
    # ---------------- (2) ink depth profiles per strength bin
    sp = np.array([m[5]['seg'] for m in pos]); stp = np.array([m[5]['strength'] for m in pos])
    PG = np.stack([prof(g, F, K) for x, g, F, K, M, m in pos]); PR = np.stack([prof(x, F, K) for x, g, F, K, M, m in pos])
    PN_gen = np.stack([prof(g, F, K) for x, g, F, K, M, m in neg]); PN_real = np.stack([prof(x, F, K) for x, g, F, K, M, m in neg])
    tm = np.array([m[5]['tmed'] for m in pos]); C = {}
    # generated on BLANK held-out papyrus with each bin's median teacher as s (the apply-time situation)
    blank = {}
    for st in ('faint', 'mid', 'strong'):
        if not (stp == st).any(): continue
        s = float(np.median(tm[stp == st])) / 255
        blank[st] = np.stack([prof(cgen.generate(G, x, M, K, s, seed=30_000 + i)[0], F, K) for i, (x, g, F, K, M, m) in enumerate(neg)])
    def amp(Pq, Pr): mr = Pr.mean(0); return float(Pq.mean(0) @ mr / (mr @ mr))
    for st in ('faint', 'mid', 'strong'):
        j = np.nonzero(stp == st)[0]
        if not len(j): continue
        c = dict(n=int(len(j)), n_seg=int(len(np.unique(sp[j]))), real=PR[j].mean(0).round(2).tolist(), gen=PG[j].mean(0).round(2).tolist(),
                 amp_gen_over_real_ci=segboot(sp[j], lambda i: amp(PG[j][i], PR[j][i])),
                 corr_gen_real=float(np.corrcoef(PG[j].mean(0), PR[j].mean(0))[0, 1]),
                 percomp_sd_real=PR[j].std(0).mean().round(2).item(), percomp_sd_gen=PG[j].std(0).mean().round(2).item())
        if st in blank:
            B = blank[st]; c['gen_on_blank'] = B.mean(0).round(2).tolist(); c['corr_blank_real'] = float(np.corrcoef(B.mean(0), PR[j].mean(0))[0, 1])
            c['amp_blank_over_real'] = amp(B, PR[j])
            mr = PR[j].mean(0); c['amp_blank_ci_blankseg'] = segboot(sg, lambda i: float(B[i].mean(0) @ mr / (mr @ mr)))
        C[st] = c
    C['neg_s0'] = dict(gen=PN_gen.mean(0).round(2).tolist(), real=PN_real.mean(0).round(2).tolist(),
                       mean_abs_gen_ci=segboot(sg, lambda i: float(np.abs(PN_gen[i].mean(0)).mean())), mean_abs_real_ci=segboot(sg, lambda i: float(np.abs(PN_real[i].mean(0)).mean())))
    R['check2_ink'] = C; print('check2 done', flush=True)
    # ---------------- (3) REPORT-ONLY CNN discriminator
    R['check3_disc_REPORT_ONLY_not_a_gate'] = {k: disc(v) for k, v in (('pos', pos), ('neg', neg))}; print('check3 done', flush=True)
    # ---------------- (4) memorisation
    R['check4_memorisation'] = memo(P, pos, neg); print('check4 done', flush=True)
    R['secs'] = round(time.time() - t0)
    json.dump(R, open(f'{a.out}/CHECK.json', 'w'), indent=1); print(json.dumps(R, indent=1)[:20000])
    save_examples(pos, neg, a.out)
def norm_crop(x, M):
    med, iqr = cgen.norm_stats(x.astype(np.float32), M); return (x.astype(np.float32) - med) / iqr
def disc(items):
    import torch, torch.nn as nn
    seg = np.array([m[5]['seg'] for m in items]); us = sorted(set(seg))
    # 2 folds of segments, balanced by item count
    cnt = sorted(((int((seg == u).sum()), u) for u in us), reverse=True); fa, fb, na, nb = [], [], 0, 0
    for c, u in cnt:
        if na <= nb: fa.append(u); na += c
        else: fb.append(u); nb += c
    X = np.stack([np.concatenate([norm_crop(x, M), M[None]]) for x, g, F, K, M, m in items] + [np.concatenate([norm_crop(g, M), M[None]]) for x, g, F, K, M, m in items]).astype(np.float32)
    y = np.r_[np.zeros(len(items)), np.ones(len(items))]; sg2 = np.r_[seg, seg]; score = np.full(len(y), np.nan)
    for test in (fa, fb):
        te = np.isin(sg2, test); tr = ~te; torch.manual_seed(0); rng = np.random.default_rng(0)
        net = nn.Sequential(nn.Conv2d(NL + 1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 1))
        opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4); Xtr, ytr = X[tr], y[tr]
        for ep in range(25):
            perm = rng.permutation(len(Xtr))
            for b in range(0, len(perm), 32):
                ii = perm[b:b + 32]; xb = Xtr[ii]
                k = int(rng.integers(4)); xb = np.ascontiguousarray(np.rot90(xb, k, axes=(2, 3)))
                lo = nn.functional.binary_cross_entropy_with_logits(net(torch.from_numpy(xb))[:, 0], torch.from_numpy(ytr[ii]).float())
                opt.zero_grad(); lo.backward(); opt.step()
        with torch.no_grad(): score[te] = net(torch.from_numpy(X[te]))[:, 0].numpy()
    return dict(n_pairs=len(items), folds=[fa, fb], auc_ci=segboot(sg2, lambda i: auc(y[i], score[i])),
                auc_fold=[auc(y[np.isin(sg2, f)], score[np.isin(sg2, f)]) for f in (fa, fb)])
def interior_patch(r, M, k=8):
    e = ndi.distance_transform_edt(np.pad(M, 1))[1:-1, 1:-1]; y, x = np.unravel_index(np.argmax(e), e.shape)
    y = int(np.clip(y - k // 2, 0, M.shape[0] - k)); x = int(np.clip(x - k // 2, 0, M.shape[1] - k)); return r[:, y:y + k, x:x + k].ravel()
def memo(P, pos, neg, nref=20000):
    ref = []
    for i in range(nref):
        rng = np.random.default_rng([4242, i]); s = None
        while s is None: s = cgen.sample_neg(P, rng, r=6, augment=False) if i % 2 else cgen.sample_pos(P, rng, r=6, augment=False)
        x, K, M, st, meta = s; inp, xn, F, med, iqr = cgen.prep(x, M, K, st); ref.append(interior_patch(xn - F, M))
    ref = np.stack(ref).astype(np.float32); rn = (ref ** 2).sum(1)
    def q(items, use_gen):
        Q = []
        for x, g, F, K, M, m in items:
            med, iqr = cgen.norm_stats(x.astype(np.float32), M); z = (g if use_gen else x).astype(np.float32)
            Q.append(interior_patch((z - F) / iqr, M))      # F is in uint8 units; (z - F) / iqr == normalised residual
        Q = np.stack(Q).astype(np.float32); d2 = (Q ** 2).sum(1)[:, None] + rn[None] - 2 * Q @ ref.T
        return np.sqrt(np.maximum(d2.min(1), 0)) / np.sqrt(Q.shape[1])
    out = {}
    for name, items in (('pos', pos), ('neg', neg)):
        seg = np.array([m[5]['seg'] for m in items]); dg, dr = q(items, True), q(items, False)
        out[name] = dict(nn_rms_gen_median=float(np.median(dg)), nn_rms_real_median=float(np.median(dr)),
                         ratio_gen_over_real_ci=segboot(seg, lambda i: float(np.median(dg[i]) / np.median(dr[i]))),
                         frac_gen_below_real_p05=float((dg < np.percentile(dr, 5)).mean()))
    out['n_ref_train_patches'] = nref; return out
def tile(a, lo, hi): return np.clip((a.astype(np.float32) - lo) / max(hi - lo, 1e-3) * 255, 0, 255).astype(np.uint8)
def save_examples(pos, neg, out, n=6):
    rows = []
    for x, g, F, K, M, m in pos[:: max(1, len(pos) // n)][:n] + neg[:: max(1, len(neg) // n)][:n]:
        lo, hi = np.percentile(x[3:12], [1, 99]); edge = (cv2.dilate(M.astype(np.uint8), np.ones((3, 3))) - M.astype(np.uint8)).astype(bool)
        t = [tile(x[l], lo, hi) for l in (4, 7, 10)] + [tile(g[l], lo, hi) for l in (4, 7, 10)] + [tile(g[7].astype(np.float32) - x[7], -30, 30)]
        t = [cv2.cvtColor(v, cv2.COLOR_GRAY2BGR) for v in t]
        for v in t[:6]: v[edge] = (0, 0, 255)
        rows.append(np.concatenate(t, 1))
    cv2.imwrite(f'{out}/examples_heldout.png', np.concatenate(rows, 0))
def dry0211(a):
    import torch, gen, factory
    torch.set_num_threads(6); os.makedirs(a.out, exist_ok=True)
    J = json.load(open(f'{cgen.DATA}/SPLIT_CGEN.json'))
    bank = gen.Bank('DISK/prizes_renders/the painter lab/cbank/c1', segments=set(J['train_segments']))
    smp = factory.Sampler(256, 211); rows = []; log = []
    for i in range(4):
        T, y0, x0, bg, pitch = smp.draw(); allow = np.ones(bg.shape[1:], bool)
        cfg = dict(gen.DEFAULT, x_scale=1.0 / pitch, units_per_window=2, surf_dst=11, cgen=dict(ckpt=a.ckpt))
        o, tr, units, masks = cgen.plant(bg, allow, bank, cfg, np.random.default_rng(100 + i), n=2)
        o0, _, units0, _ = cgen.plant(bg, allow, bank, dict(cfg, cgen=dict(ckpt=a.ckpt, zero_strength=True)), np.random.default_rng(100 + i), n=2)
        o2, *_ = cgen.plant(bg, allow, bank, cfg, np.random.default_rng(100 + i), n=2); det = bool(np.array_equal(o, o2))
        K = np.any(masks, 0) if masks else np.zeros(bg.shape[1:], bool); M = cgen.dil(K, 6)
        ch = o != bg; assert not ch[:3].any() and not ch[20:].any() and not ch[:, ~M].any(), 'apply touched px outside M / layers 3..19'
        lo, hi = np.percentile(bg[5:15], [1, 99]); edge = (cv2.dilate(M.astype(np.uint8), np.ones((3, 3))) - M.astype(np.uint8)).astype(bool)
        t = [tile(bg[l], lo, hi) for l in (8, 11, 14)] + [tile(o[l], lo, hi) for l in (8, 11, 14)] + [tile(o0[11], lo, hi), tile(o[11].astype(np.float32) - bg[11], -30, 30)]
        t = [cv2.cvtColor(v, cv2.COLOR_GRAY2BGR) for v in t]
        for v in t[3:7]: v[edge] = (0, 0, 255)
        rows.append(np.concatenate(t, 1))
        d = (o.astype(np.float32) - bg)[3:20]; d0 = (o0.astype(np.float32) - bg)[3:20]
        log.append(dict(turn=T, y0=y0, x0=x0, pitch=pitch, units=[dict(src=u['src'], strength=u['strength'], s_code=u['s_code']) for u in units], deterministic=det,
                        ink_px=int(K.sum()), mean_diff_in_K_by_layer=d[:, K].mean(1).round(2).tolist() if K.any() else None,
                        zero_strength_mean_diff_in_K=d0[:, K].mean(1).round(2).tolist() if K.any() else None))
        np.savez_compressed(f'{a.out}/dry_{i}.npz', bg=bg, out=o, out_s0=o0, truth=tr, K=K)
    cv2.imwrite(f'{a.out}/DRY_0211_cols_bg8-11-14_out8-11-14_s0-11_diff11.png', np.concatenate(rows, 0))
    json.dump(dict(DRY='DRY apply, not a result', ckpt=a.ckpt, crops=log), open(f'{a.out}/DRY_0211.json', 'w'), indent=1)
    print(json.dumps(log, indent=0))

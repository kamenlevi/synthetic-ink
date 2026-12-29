"""Checks for the cgen Δ-form on HELD-OUT public windows (SPLIT_CGEN val segments; the operator never trained on them) + DRY 0211 apply.
Per held-out ink unit: input = matched blank spot of the same window (as in training), w / s from the real unit; compared with the real unit.
(0) zero dose: s = 0 and w = 0 -> output byte-identical to the input (every item).
(1) texture: per-layer sd inside the stroke core vs outside, generated vs real; DoG band power ratio inside / outside (finest band .5-1 px:
    target |gen / real - 1| <= 3 %), segment-block bootstrap CI.
(2) ink: per-layer mean of (x - sigma-12 background) over the stroke core (w >= .5) per strength bin: generated vs real (D1-style residual)
    vs the untouched blank input; amplitude ratio (projection on the real mean profile) with segment-block bootstrap CI.
(3) REPORT-ONLY, not a gate: from-scratch CNN real vs generated crop (17 layers + w), 2-fold by held-out segment; baseline real vs blank input.
(4) memorisation: NN rms of 8x8x17 residual patches at the stroke centre: generated -> training vs held-out real -> training.
argus3 is not used; no accuracy on synthetic ink is computed."""
import os, sys, json, time
import numpy as np, cv2
from scipy import ndimage as ndi
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cgen, cgen_d as C
from cgen_check import segboot, auc, tile
from cgen import NL
BANDS = [(.5, 1), (1, 2), (2, 4)]
def dog_e(x, m, a, b):
    x = x.astype(np.float32); d = np.stack([cv2.GaussianBlur(l, (0, 0), a) - cv2.GaussianBlur(l, (0, 0), b) for l in x]); return float((d[:, m] ** 2).mean())
def collect(V, net, seed=5):
    items = []; zero_ok = True
    for ci in range(len(V.comps)):
        d = C.sample_pair(V, np.random.default_rng([seed, ci]), comp=ci, augment=False)
        if d is None: continue
        out = C.apply(net, d['xb'], d['w'], d['s'], seed=10_000 + ci)
        zero_ok &= np.array_equal(C.apply(net, d['xb'], d['w'], 0.0, 1), d['xb']) and np.array_equal(C.apply(net, d['xb'], 0 * d['w'], d['s'], 1), d['xb'])
        m = d['meta']; d['okb'] = V.okb[m['win']][m['by']:m['by'] + C.SD, m['bx']:m['bx'] + C.SD]
        d['out'] = out; d['Bt'] = C.bgconv(d['xb'], np.ones(d['w'].shape, bool)); d['Br'] = C.bgconv(d['xr'], d['okr']); items.append(d)
    return items, bool(zero_ok)
def check(a):
    import torch
    t0 = time.time(); os.makedirs(a.out, exist_ok=True); torch.set_num_threads(6)
    V = C.PackD(a.val); P = C.PackD(a.pack); assert not set(P.meta['segs']) & set(V.meta['segs'])
    net = C.load_net(a.ckpt); it, zok = collect(V, net)
    R = dict(form='delta', bmatch_rms_grey_pct10_50_90=None, ckpt=a.ckpt, ckpt_md5=cgen.md5f(a.ckpt), n=len(it), check0_zero_dose_identical=zok)
    R['bmatch_rms_grey_pct10_50_90'] = np.percentile([d['meta'].get('bmatch', np.nan) for d in it], [10, 50, 90]).round(2).tolist()
    seg = np.array([d['meta']['seg'] for d in it]); stp = np.array([d['meta']['strength'] for d in it]); print('collected', len(it), zok, flush=True)
    core = [d['w'] >= .5 for d in it]
    far = [~cgen.dil(d['w'] > .02, 8) for d in it]
    # (1) texture
    T = dict(); sd = {k: [] for k in ('gen_in', 'gen_out', 'real_in', 'real_out', 'blank_in')}; E = {}
    for d, c, f in zip(it, core, far):
        fo = f & d['okr']
        sd['gen_in'].append(d['out'][:, c].std(1)); sd['gen_out'].append(d['out'][:, f & d['okb']].std(1)); sd['blank_in'].append(d['xb'][:, c].std(1))
        sd['real_in'].append(d['xr'][:, c].std(1)); sd['real_out'].append(d['xr'][:, fo].std(1) if fo.sum() > 50 else np.full(NL, np.nan))
    sd = {k: np.stack(v) for k, v in sd.items()}
    for b in BANDS:
        e = np.array([[dog_e(d['out'], c, *b), dog_e(d['out'], f & d['okb'], *b), dog_e(d['xr'], c, *b), dog_e(d['xr'], f & d['okr'], *b) if (f & d['okr']).sum() > 50 else np.nan,
                       dog_e(d['xb'], c, *b), dog_e(d['xb'], f & d['okb'], *b)] for d, c, f in zip(it, core, far)]); E[b] = e   # 'out' = blank papyrus px >= 8 px from the stroke
    ok = np.isfinite(E[BANDS[0]][:, 3]) & np.array([c.sum() > 20 for c in core])
    def rel(e, idx):
        idx = idx[ok[idx]]; rg = np.mean(e[idx, 0]) / np.mean(e[idx, 1]); rr = np.mean(e[idx, 2]) / np.mean(e[idx, 3]); return rg / rr
    for b in BANDS:
        e = E[b]; key = f'dog{b[0]}-{b[1]}'
        T[key] = dict(in_over_out_gen=float(e[ok, 0].mean() / e[ok, 1].mean()), in_over_out_real=float(e[ok, 2].mean() / e[ok, 3].mean()),
                      in_over_out_blank_input=float(e[ok, 4].mean() / e[ok, 5].mean()), gen_over_real_ci=segboot(seg, lambda i: rel(e, i)))
        for st in ('faint', 'mid', 'strong'):
            j = np.nonzero(stp == st)[0]
            if len(j): T[key][f'gen_over_real_{st}_ci'] = segboot(seg[j], lambda i: rel(e[j], i))
    T['sd_core_over_out_gen'] = float(np.nanmean(sd['gen_in']) / np.nanmean(sd['gen_out'])); T['sd_core_over_out_real'] = float(np.nanmean(sd['real_in']) / np.nanmean(sd['real_out']))
    T['sd_core_gen_over_real_ci'] = segboot(seg, lambda i: float(np.nanmean(sd['gen_in'][i]) / np.nanmean(sd['real_in'][i])))
    T['sd_core_blank_over_real_ci'] = segboot(seg, lambda i: float(np.nanmean(sd['blank_in'][i]) / np.nanmean(sd['real_in'][i])))
    R['check1_texture'] = T; print('check1 done', flush=True)
    # (2) ink depth profiles
    PG = np.stack([(d['out'].astype(np.float32) - d['Bt'])[:, c].mean(1) for d, c in zip(it, core)])
    PB = np.stack([(d['xb'].astype(np.float32) - d['Bt'])[:, c].mean(1) for d, c in zip(it, core)])
    PR = np.stack([(d['xr'].astype(np.float32) - d['Br'])[:, c].mean(1) for d, c in zip(it, core)])
    def amp(Q, Pr): mr = Pr.mean(0); return float(Q.mean(0) @ mr / (mr @ mr))
    K2 = {}
    for st in ('faint', 'mid', 'strong', 'all'):
        j = np.arange(len(it)) if st == 'all' else np.nonzero(stp == st)[0]
        if not len(j): continue
        K2[st] = dict(n=int(len(j)), n_seg=int(len(set(seg[j]))), real=PR[j].mean(0).round(2).tolist(), gen=PG[j].mean(0).round(2).tolist(), blank_input=PB[j].mean(0).round(2).tolist(),
                      amp_gen_ci=segboot(seg[j], lambda i: amp(PG[j][i], PR[j][i])), amp_blank_ci=segboot(seg[j], lambda i: amp(PB[j][i], PR[j][i])),
                      corr_gen_real=float(np.corrcoef(PG[j].mean(0) - PB[j].mean(0), PR[j].mean(0))[0, 1]),
                      corr_full_gen_real_ci=segboot(seg[j], lambda i: float(np.corrcoef(PG[j][i].mean(0), PR[j][i].mean(0))[0, 1])),
                      corr_delta_only_real_ci=segboot(seg[j], lambda i: float(np.corrcoef(PG[j][i].mean(0) - PB[j][i].mean(0), PR[j][i].mean(0))[0, 1])),
                      corr_blank_input_real_ci=segboot(seg[j], lambda i: float(np.corrcoef(PB[j][i].mean(0), PR[j][i].mean(0))[0, 1])),
                      percomp_sd_real=float(PR[j].std(0).mean()), percomp_sd_gen=float(PG[j].std(0).mean()))
    R['check2_ink'] = K2; print('check2 done', flush=True)
    # (3) REPORT-ONLY discriminator
    def nrm(x, okm): v = x[:, okm].astype(np.float32); q1, m, q3 = np.percentile(v, [25, 50, 75]); return (x.astype(np.float32) - m) / max(q3 - q1, 1)
    Xr = [np.concatenate([nrm(d['xr'], d['okr']), d['w'][None]]) for d in it]
    Xg = [np.concatenate([nrm(d['out'], np.ones_like(d['okr'])), d['w'][None]]) for d in it]
    Xb = [np.concatenate([nrm(d['xb'], np.ones_like(d['okr'])), d['w'][None]]) for d in it]
    R['check3_disc_REPORT_ONLY_not_a_gate'] = dict(real_vs_gen=disc(Xr, Xg, seg), baseline_real_vs_blank_input=disc(Xr, Xb, seg)); print('check3 done', flush=True)
    # (4) memorisation
    R['check4_memorisation'] = memo(P, it); R['secs'] = round(time.time() - t0)
    json.dump(R, open(f'{a.out}/CHECK.json', 'w'), indent=1); print(json.dumps(R, indent=1)[:30000]); examples(it, a.out)
def disc(Xa, Xb, seg):
    import torch, torch.nn as nn
    us = sorted(set(seg)); cnt = sorted(((int((seg == u).sum()), u) for u in us), reverse=True); fa, fb, na, nb = [], [], 0, 0
    for c, u in cnt:
        if na <= nb: fa.append(u); na += c
        else: fb.append(u); nb += c
    X = np.stack(Xa + Xb).astype(np.float32); y = np.r_[np.zeros(len(Xa)), np.ones(len(Xb))]; sg = np.r_[seg, seg]; score = np.full(len(y), np.nan)
    for test in (fa, fb):
        te = np.isin(sg, test); torch.manual_seed(0); rng = np.random.default_rng(0)
        net = nn.Sequential(nn.Conv2d(NL + 1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 1))
        opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4); Xtr, ytr = X[~te], y[~te]
        for ep in range(25):
            perm = rng.permutation(len(Xtr))
            for b in range(0, len(perm), 32):
                ii = perm[b:b + 32]; xb = np.ascontiguousarray(np.rot90(Xtr[ii], int(rng.integers(4)), axes=(2, 3)))
                lo = nn.functional.binary_cross_entropy_with_logits(net(torch.from_numpy(xb))[:, 0], torch.from_numpy(ytr[ii]).float()); opt.zero_grad(); lo.backward(); opt.step()
        with torch.no_grad(): score[te] = net(torch.from_numpy(X[te]))[:, 0].numpy()
    return dict(n_pairs=len(Xa), folds=[fa, fb], auc_ci=segboot(sg, lambda i: auc(y[i], score[i])), auc_fold=[auc(y[np.isin(sg, f)], score[np.isin(sg, f)]) for f in (fa, fb)])
def cpatch(r, w, k=8):
    y, x = np.unravel_index(np.argmax(cv2.GaussianBlur(w, (0, 0), 2)), w.shape); y = int(np.clip(y - k // 2, 0, w.shape[0] - k)); x = int(np.clip(x - k // 2, 0, w.shape[1] - k))
    return r[:, y:y + k, x:x + k].ravel()
def memo(P, it, nref=8000):
    ref = []
    for i in range(nref):
        d = None; rng = np.random.default_rng([4242, i])
        while d is None: d = C.sample_pair(P, rng, augment=False)
        Br = C.bgconv(d['xr'], d['okr']); m, q = C.robust(d['xr'].astype(np.float32)); ref.append(cpatch((d['xr'] - Br) / q, d['w']))
    ref = np.stack(ref).astype(np.float32); rn = (ref ** 2).sum(1); seg = np.array([d['meta']['seg'] for d in it])
    def nn_(Q): Q = np.stack(Q).astype(np.float32); d2 = (Q ** 2).sum(1)[:, None] + rn[None] - 2 * Q @ ref.T; return np.sqrt(np.maximum(d2.min(1), 0) / Q.shape[1])
    dg = nn_([cpatch((d['out'] - d['Bt']) / C.robust(d['xb'].astype(np.float32))[1], d['w']) for d in it])
    dr = nn_([cpatch((d['xr'] - d['Br']) / C.robust(d['xr'].astype(np.float32))[1], d['w']) for d in it])
    db = nn_([cpatch((d['xb'] - d['Bt']) / C.robust(d['xb'].astype(np.float32))[1], d['w']) for d in it])   # the generator's own (blank) input
    return dict(n_ref_train=nref, nn_rms_gen_median=float(np.median(dg)), nn_rms_real_median=float(np.median(dr)), nn_rms_blank_input_median=float(np.median(db)),
                ratio_gen_over_blank_input_ci=segboot(seg, lambda i: float(np.median(dg[i]) / np.median(db[i]))),
                ratio_gen_over_real_ci=segboot(seg, lambda i: float(np.median(dg[i]) / np.median(dr[i]))), frac_gen_below_real_p05=float((dg < np.percentile(dr, 5)).mean()))
def examples(it, out, n=10):
    rows = []
    for d in it[:: max(1, len(it) // n)][:n]:
        lo, hi = np.percentile(d['xr'][3:12], [1, 99]); w = d['w']; e = (cv2.dilate((w > .5).astype(np.uint8), np.ones((3, 3))) - (w > .5)).astype(bool)
        t = [tile(d['xr'][l], lo, hi) for l in (4, 7, 10)] + [tile(d['xb'][l], lo, hi) for l in (7,)] + [tile(d['out'][l], lo, hi) for l in (4, 7, 10)] + \
            [tile(d['out'][7].astype(np.float32) - d['xb'][7], -15, 15)]
        t = [cv2.cvtColor(v, cv2.COLOR_GRAY2BGR) for v in t]
        for v in t[:7]: v[e] = (0, 0, 255)
        rows.append(np.concatenate(t, 1))
    cv2.imwrite(f'{out}/examples_cols_real4-7-10_blank7_gen4-7-10_diff7.png', np.concatenate(rows, 0))
def dry0211(a):
    import torch, gen, factory
    torch.set_num_threads(6); os.makedirs(a.out, exist_ok=True); J = json.load(open(f'{cgen.DATA}/SPLIT_CGEN.json'))
    bank = gen.Bank('DISK/prizes_renders/the painter lab/cbank/c1', segments=set(J['train_segments'])); smp = factory.Sampler(256, 211); rows = []; log = []
    for i in range(4):
        T, y0, x0, bg, pitch = smp.draw(); allow = np.ones(bg.shape[1:], bool)
        cfg = dict(gen.DEFAULT, x_scale=1.0 / pitch, units_per_window=2, surf_dst=11, cgen_d=dict(ckpt=a.ckpt))
        o, tr, units, masks = C.plant(bg, allow, bank, cfg, np.random.default_rng(100 + i), n=2)
        o0, *_ = C.plant(bg, allow, bank, dict(cfg, cgen_d=dict(ckpt=a.ckpt, zero_strength=True)), np.random.default_rng(100 + i), n=2)
        o2, *_ = C.plant(bg, allow, bank, cfg, np.random.default_rng(100 + i), n=2)
        K = np.any(masks, 0) if masks else np.zeros(bg.shape[1:], bool); ch = o != bg
        assert not ch[:3].any() and not ch[20:].any() and np.array_equal(o0, bg)
        lo, hi = np.percentile(bg[5:15], [1, 99]); e = (cv2.dilate(K.astype(np.uint8), np.ones((3, 3))) - K.astype(np.uint8)).astype(bool)
        t = [tile(bg[l], lo, hi) for l in (8, 11, 14)] + [tile(o[l], lo, hi) for l in (8, 11, 14)] + [tile(o[l].astype(np.float32) - bg[l], -15, 15) for l in (8, 11)]
        t = [cv2.cvtColor(v, cv2.COLOR_GRAY2BGR) for v in t]
        for v in t[3:6]: v[e] = (0, 0, 255)
        rows.append(np.concatenate(t, 1)); d = (o.astype(np.float32) - bg)[3:20]
        log.append(dict(turn=T, y0=y0, x0=x0, pitch=pitch, units=[dict(src=u['src'], strength=u['strength'], s_code=u['s_code']) for u in units], deterministic=bool(np.array_equal(o, o2)),
                        zero_dose_identical=bool(np.array_equal(o0, bg)), ink_px=int(K.sum()), changed_vox=int(ch.sum()),
                        mean_diff_in_K_by_layer=d[:, K].mean(1).round(2).tolist() if K.any() else None))
        np.savez_compressed(f'{a.out}/dry_{i}.npz', bg=bg, out=o, truth=tr, K=K)
    cv2.imwrite(f'{a.out}/DRY_0211_cols_bg8-11-14_out8-11-14_diff8-11.png', np.concatenate(rows, 0))
    json.dump(dict(DRY='DRY apply, not a result', ckpt=a.ckpt, crops=log), open(f'{a.out}/DRY_0211.json', 'w'), indent=1); print(json.dumps(log, indent=0))

"""v4.1: cg4_v41 (midpoint, 16 steps) and, per item, the window and corner of the letter (letter_win / letter_yx: real, gen, gen0, and the letter of tp) and of the blank spot (spot_win / spot_yx: blank, blank0, paste, tp).
cgen v4 checks (held-out fold only; argus3 not used; no accuracy on synthetic ink). Two stages:
  rows: check.py rows --data PACK --ckpt fold<f>/final.pt --out DIR [--n 150] [--steps 32] [--device cuda|cpu] [--mem_q 40] [--dry]
        model f on segments of fold 1 - f -> ROWS_<f>.npz (per-item measurements) + EX_<f>.npz (example crops). Refuses a checkpoint that is not at its planned
        last step, unless --dry.
  pool: check.py pool --rows ROWS_0.npz [ROWS_1.npz] --out CHECK.json [--nb 1000]
Items: up to n ink components per bin, round-robin over segments, halo r = 8. Versions measured per item:
  blank = untouched teacher-blank crop, with the ink item's halo shape as the hidden region; blank0 = that region regenerated at strength 0 (CHECK A, FIRST);
  blank0t = the same with the 4-px variance-preserving taper; paste = CONTROL: another blank spot of the SAME window pasted in under the same shape (the operation the
  judge reads as ink; the checks must detect it, or they have no power); real = untouched inked crop; gen = ink regenerated in place; gen0 = strength 0 there
  (null); tp = the ink's teacher field painted on the blank.
Per crop: prof[17] = mean over the ink mask K of (x - F), F = smooth fill from visible px only, shared by all versions of a spot (a shared F error can correlate by
  itself: gen0 is the null); inside the hidden region M: mean, sd, q1 / q99 / q99.9, DoG power in 4 bands, share at 0 / 255; empty bins (obs_v5d definition) on K;
  RING = 3 px on each side of the halo border: gradient magnitude, DoG .5-1 and 1-2 power; ring_in_* = its inner half (generated voxels only).
CNN: a small from-scratch network per pair (blank0 / blank0t / paste vs blank, gen vs real) on 96 x 96 crops + M, cross-fit over 2 halves of the held-out segments.
Memorisation: NCC (per-layer mean removed) of a 12 x 12 x 17 patch at the ink centre against EVERY position of EVERY training window in 8 orientations; distance =
  sqrt(2 (1 - max NCC)); generated vs real held-out vs control (training patches + 30 % noise, must come out clearly nearer)."""
import argparse, json, os, sys, time, warnings
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import cg4_v41 as cg4
from cg4_v41 import NL, BINS
BANDS = [(.5, 1), (1, 2), (2, 4), (4, 8)]; VERS = ('real', 'gen', 'gen0', 'blank', 'blank0', 'blank0t', 'paste', 'tp'); PAIRS = (('blank0', 'blank'), ('blank0t', 'blank'), ('paste', 'blank'), ('gen', 'real')); CS = 96
SC = ['mean', 'sd', 'q1', 'q99', 'q999'] + [f'band{a}-{b}' for a, b in BANDS] + ['ring_grad', 'ring_band.5-1', 'ring_band1-2', 'ring_in_band.5-1', 'ring_in_band1-2', 'empty_bins', 'zero', 'sat']; KP = 12
_G = lambda X, s: cv2.GaussianBlur(X, (0, 0), s)
def measure(x, M, K, Fg):
    xf = x.astype(np.float32); X = np.ascontiguousarray(np.moveaxis(xf, 0, -1)); v = x[:, M]; q = np.percentile(v, [1, 99, 99.9]); g = {s: _G(X, s) for s in (.5, 1, 2, 4, 8)}
    bands = [float(((g[a] - g[b])[M] ** 2).mean()) for a, b in BANDS]; w = x[:16][:, K].ravel(); h = np.bincount(w, minlength=256)[int(w.min()):int(w.max()) + 1]
    gy, gx = np.gradient(xf, axis=(1, 2)); rg = cg4.border(M); ri = rg & M; D = [(g[a] - g[b]) ** 2 for a, b in BANDS[:2]]
    return (xf - Fg)[:, K].mean(1), [float(v.mean()), float(v.std(1).mean()), *q, *bands, float(np.hypot(gy, gx)[:, rg].mean()), *[float(d[rg].mean()) for d in D], *[float(d[ri].mean()) for d in D], float((h == 0).sum()), float((v == 0).mean()), float((v == 255).mean())]
def pick(P, n, rng):
    """n components per bin, round-robin over segments in a seeded order (no segment dominates)"""
    out = []; sg = np.array([P.segs[int(i)] for i in P.comps[:, 0]])
    for b in BINS:
        by = {s: list(rng.permutation(P.by[b][sg[P.by[b]] == s])) for s in sorted(set(sg[P.by[b]]))}; got = []
        while len(got) < n and any(by.values()):
            for s in by:
                if by[s] and len(got) < n: got.append(int(by[s].pop()))
        out += got
    return out
def patch_at(x, K):
    y, xx = np.unravel_index(np.argmax(_G(K.astype(np.float32), 3)), K.shape); h = KP // 2; y = int(np.clip(y, h, K.shape[0] - h)); xx = int(np.clip(xx, h, K.shape[1] - h)); return x[:, y - h:y + h, xx - h:xx + h].astype(np.float32)
def nn_dist(Q, P, dev):
    import torch, torch.nn.functional as Fn
    q = torch.from_numpy(np.stack(Q)).to(dev); q = q - q.mean((2, 3), keepdim=True); q = q / q.flatten(1).norm(dim=1)[:, None, None, None].clamp(min=1e-6)
    O = torch.cat([torch.rot90(z, k, (2, 3)) for z in (q, q.flip(3)) for k in range(4)]); best = torch.full((len(Q),), -1., device=dev); one = torch.ones(NL, 1, KP, KP, device=dev)
    with torch.no_grad():
        for i in range(P.N):
            for y in range(0, 1024, 256):                                                        # strips keep memory small
                a = torch.from_numpy(np.array(P.sv[i][:, y:y + 256 + KP - 1], np.float32)).to(dev)[None]; a = a - 110
                va = (Fn.conv2d(a * a, one, groups=NL) - Fn.conv2d(a, one, groups=NL) ** 2 / KP ** 2).sum(1).clamp(min=1).sqrt()[0]
                best = torch.maximum(best, (Fn.conv2d(a, O)[0] / va).flatten(1).amax(1).reshape(8, -1).amax(0))
    return np.sqrt(np.maximum(2 * (1 - best.cpu().numpy()), 0))
def crop96(x, M):
    y, xx = np.nonzero(M); y0, x0 = (int(np.clip(q.mean() - CS // 2, 0, cg4.S - CS)) for q in (y, xx)); return x[:, y0:y0 + CS, x0:x0 + CS], M[y0:y0 + CS, x0:x0 + CS]
def disc(Xa, Xb, Ms, seg, dev, ep=30):
    """a / b = two versions of the same spots; returns cross-fit logits (n, 2), trained on one half of the segments and scored on the other"""
    import torch, torch.nn as nn
    def N(x): x = x.astype(np.float32); q = np.percentile(x, [25, 50, 75]); return (x - q[1]) / max(q[2] - q[0], 1)
    X = np.stack([np.concatenate([N(x), m[None]]) for V in (Xa, Xb) for x, m in zip(V, Ms)]).astype(np.float32); n = len(Xa); y = np.r_[np.ones(n), np.zeros(n)].astype(np.float32); us = np.random.default_rng(3).permutation(np.unique(seg)); out = np.full(2 * n, np.nan)
    for h in (0, 1):
        te = np.tile(np.isin(seg, us[h::2]), 2); tr = np.nonzero(~te)[0]
        if not te.any() or not len(tr): continue
        torch.manual_seed(0); r = np.random.default_rng(0); L = []; c = NL + 1
        for w in (48, 64, 96, 96): L += [nn.Conv2d(c, w, 3, padding=1), nn.GroupNorm(8, w), nn.ReLU(), nn.MaxPool2d(2)]; c = w
        net = nn.Sequential(*L, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(c, 1)).to(dev); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-3)
        for _ in range(ep):
            p = r.permutation(tr)
            for b in range(0, len(p), 32):
                i = p[b:b + 32]; z = np.rot90(X[i], int(r.integers(4)), axes=(2, 3)); z = np.ascontiguousarray(z[..., ::-1] if r.integers(2) else z)
                lo = nn.functional.binary_cross_entropy_with_logits(net(torch.from_numpy(z).to(dev))[:, 0], torch.from_numpy(y[i]).to(dev)); opt.zero_grad(); lo.backward(); opt.step()
        net.eval(); ii = np.nonzero(te)[0]
        with torch.no_grad(): out[ii] = np.concatenate([net(torch.from_numpy(X[ii[b:b + 64]]).to(dev))[:, 0].cpu().numpy() for b in range(0, len(ii), 64)])
    return out.reshape(2, n).T
def rows(a):
    import torch
    t0 = time.time(); os.makedirs(a.out, exist_ok=True); torch.set_num_threads(6 if a.device == 'cpu' else 2); cv2.setNumThreads(1); net, ck = cg4.load(a.ckpt, a.device); f = ck['cfg']['fold']
    if not a.dry: assert ck['step'] == ck['cfg']['steps'], f"checkpoint at step {ck['step']}, planned {ck['cfg']['steps']}: not evaluated"
    V = cg4.Pack(a.data, 1 - f, a.nwin or None); assert not set(V.segs) & set(ck['cfg']['segs']), 'LEAK: held-out segment in the training fold'
    I = []
    for j, ci in enumerate(pick(V, a.n, np.random.default_rng([7, f]))):
        rng = np.random.default_rng([11, f, ci]); d = V.pos(rng, comp=ci, r=cg4.R_APPLY, mode='own')
        if d is None: continue
        b = V.neg(rng, d=d)
        if b is None: continue
        o = V.blank_for(d['M'], rng, 4000, win=b['wi'])
        if o is None: continue
        i, y, x = o; pz = np.array(b['x']); pz[:, d['M']] = V.sv[i][:, y:y + cg4.S, x:x + cg4.S][:, d['M']]; b['paste'] = pz; I.append((ci, d, b))
    print('items', len(I), {b: sum(d['st'] == b for _, d, _ in I) for b in BINS}, f'{time.time() - t0:.0f}s', flush=True); PR, SCV, meta, ex, qg, qr, wn = [], [], [], [], [], [], []; CR = {v: [] for p in PAIRS for v in p}; CM = []; same = True
    for s in range(0, len(I), a.bs):
        B = I[s:s + a.bs]; jobs = []                                                              # (x, M, T, pap, seed)
        for ci, d, b in B:
            T0 = np.where(d['M'], 0, d['T']).astype(np.uint8); jobs += [(d['x'], d['M'], d['T'], d['pap'], 100000 + ci), (d['x'], d['M'], T0, d['pap'], 200000 + ci), (b['x'], b['M'], b['T'], b['pap'], 300000 + ci), (b['x'], b['M'], np.maximum(b['T'], b['Tsrc']), b['pap'], 400000 + ci)]
        g = cg4.generate(net, *[[q[k] for q in jobs] for k in (0, 1, 2, 4)], steps=a.steps, paps=[q[3] for q in jobs], device=a.device, solver=a.solver)
        j2 = jobs[2::4]; gt = cg4.generate(net, *[[q[k] for q in j2] for k in (0, 1, 2, 4)], steps=a.steps, paps=[q[3] for q in j2], device=a.device, taper=4, solver=a.solver)
        for k, (ci, d, b) in enumerate(B):
            G = g[4 * k:4 * k + 4]; same &= all(np.array_equal(o[:, ~d['M']], x[:, ~d['M']]) for o, x in zip([*G, gt[k]], (d['x'], d['x'], b['x'], b['x'], b['x'])))
            Fd, Fb = [(lambda p: p[3] * p[2] + p[1])(cg4.prep(q['x'], q['M'], q['T'], q['pap'])) for q in (d, b)]
            m = [measure(x, d['M'], d['K'], F) for x, F in ((d['x'], Fd), (G[0], Fd), (G[1], Fd), (b['x'], Fb), (G[2], Fb), (gt[k], Fb), (b['paste'], Fb), (G[3], Fb))]
            for v, x in (('real', d['x']), ('gen', G[0]), ('blank', b['x']), ('blank0', G[2]), ('blank0t', gt[k]), ('paste', b['paste'])): CR[v].append(np.array(crop96(x, d['M'])[0]))
            CM.append(crop96(d['x'], d['M'])[1]); PR.append([q[0] for q in m]); SCV.append([q[1] for q in m])
            meta.append((d['st'], d['seg'], b['seg'], d['win'], ci, d['tmed'], int(d['K'].sum()), int(d['M'].sum()))); wn.append((d['win'], d['y0'], d['x0'], b['win'], b['y0'], b['x0'])); qg.append(patch_at(G[0], d['K'])); qr.append(patch_at(d['x'], d['K']))
            if len(ex) < 24 and (s // a.bs) % max(1, len(I) // a.bs // 12) == 0: ex.append(np.stack([d['x'], G[0], G[1], b['x'], G[2], gt[k], b['paste'], G[3], np.repeat((d['K'] * 1 + d['M'] * 1)[None], NL, 0).astype(np.uint8)]))
        print(f'{s + len(B)}/{len(I)} {time.time() - t0:.0f}s', flush=True)
    assert same, 'visible voxels changed'; st = np.array([m[0] for m in meta]); r = np.random.default_rng(5); sel = np.concatenate([r.permutation(np.nonzero(st == b)[0])[:a.mem_q] for b in BINS]).astype(int); mem = {}
    cn = {}
    for x, y in PAIRS:
        w = np.array([m[2] if y == 'blank' else m[1] for m in meta]); cn[f'cnn_{x}'] = disc(CR[x], CR[y], CM, w, a.device, a.cnn_ep); print('cnn', x, f'{time.time() - t0:.0f}s', flush=True)
    del V, CR; Tn = cg4.Pack(a.data, f, a.nwin or None); assert set(Tn.segs) <= set(ck['cfg']['segs'])
    if len(sel):
        ctl = []
        for c in r.choice(len(Tn.comps), min(10, len(Tn.comps)), replace=False):
            d = Tn.pos(np.random.default_rng([13, int(c)]), comp=int(c), r=8, mode='own')
            if d is not None: p = patch_at(d['x'], d['K']); ctl.append(p + r.standard_normal(p.shape).astype(np.float32) * .3 * p.std())
        D = nn_dist([qg[i] for i in sel] + [qr[i] for i in sel] + ctl, Tn, a.device); n = len(sel); mem = dict(mem_idx=sel, mem_gen=D[:n], mem_real=D[n:2 * n], mem_ctl=D[2 * n:])
    np.savez(f'{a.out}/ROWS_{f}.npz', prof=np.array(PR), sc=np.array(SCV), st=st, seg=np.array([m[1] for m in meta]), bseg=np.array([m[2] for m in meta]), meta=json.dumps(meta), fold=f, dry=a.dry, ckpt_md5=cg4.md5f(a.ckpt), ckpt_step=ck['step'], gen_steps=a.steps, solver=a.solver, cg4_md5=cg4.md5f(cg4.__file__), letter_win=np.array([q[0] for q in wn]), letter_yx=np.array([q[1:3] for q in wn]), spot_win=np.array([q[3] for q in wn]), spot_yx=np.array([q[4:] for q in wn]), check_md5=cg4.md5f(os.path.abspath(__file__)), **cn, **mem)
    np.savez_compressed(f'{a.out}/EX_{f}.npz', ex=np.array(ex)); print(f'ROWS_{f}.npz', len(meta), 'items,', f'{time.time() - t0:.0f}s', flush=True)
# ---------------------------------------------------------------- pooled statistics
def boot(seg, f, nb, seed=0):
    us = np.unique(seg); by = {u: np.nonzero(seg == u)[0] for u in us}; rng = np.random.default_rng(seed); v = []
    for _ in range(nb): v.append(f(np.concatenate([by[u] for u in rng.choice(us, len(us))])))
    v = np.array(v, float); v = v[np.isfinite(v)]; p = f(np.arange(len(seg))); return [round(float(p), 4)] + ([round(float(q), 4) for q in np.percentile(v, [2.5, 97.5])] if len(us) > 1 and len(v) else [None, None])
def corr(a, b): return float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else np.nan
def auc_sym(x, y): u = auc(x, y); return max(u, 1 - u)
def auc(x, y):
    from scipy.stats import rankdata
    r = rankdata(np.r_[x, y]); u = (r[:len(x)].sum() - len(x) * (len(x) + 1) / 2) / (len(x) * len(y)); return float(u)
def halves(P, seg, rng, k=300):
    us = np.unique(seg); v = []
    if len(us) < 4: return None
    for _ in range(k): h = np.isin(seg, rng.permutation(us)[:len(us) // 2]); v.append(corr(P[h].mean(0), P[~h].mean(0)))
    return [round(float(q), 4) for q in np.percentile(v, [50, 2.5, 97.5])]
def pool(a):
    Z = [np.load(p) for p in a.rows]; assert len({int(z['fold']) for z in Z}) == len(Z); cat = lambda k: np.concatenate([z[k] for z in Z]); prof, sc, st, seg, bseg = map(cat, ('prof', 'sc', 'st', 'seg', 'bseg')); V = {v: i for i, v in enumerate(VERS)}; S = {s: i for i, s in enumerate(SC)}
    R = dict(dry=bool(any(bool(z['dry']) for z in Z)), models=[dict(train_fold=int(z['fold']), ckpt_md5=str(z['ckpt_md5']), step=int(z['ckpt_step'])) for z in Z], rows_md5=[cg4.md5f(p) for p in a.rows], versions=VERS, both_folds=len(Z) == 2, bins={})
    if R['dry']: R['WARNING'] = 'DRY smoke: not a result'
    for b in BINS + ('all',):
        j = np.nonzero(st == b)[0] if b != 'all' else np.arange(len(st))
        if len(j) < 2: R['bins'][b] = dict(n=int(len(j))); continue
        p, q, g, gb = prof[j], sc[j], seg[j], bseg[j]; pr = p[:, V['real']]; nb = a.nb; o = dict(n=int(len(j)), n_seg=int(len(set(g))))
        for key, x, y, gg in (('A_strength0_on_blank_vs_untouched', 'blank0', 'blank', gb), ('A_alt_taper_vs_untouched', 'blank0t', 'blank', gb), ('A_control_paste_vs_untouched', 'paste', 'blank', gb), ('B_in_place_ink_vs_real', 'gen', 'real', g), ('B_null_strength0_at_ink_vs_real', 'gen0', 'real', g)):
            t = {}
            for s in SC:
                X, Y = q[:, V[x], S[s]], q[:, V[y], S[s]]
                if 'band' in s or s in ('sd', 'ring_grad'): t[s + '_ratio'] = boot(gg, lambda i: float(np.exp(np.mean(np.log(X[i] + 1e-6) - np.log(Y[i] + 1e-6)))), nb)
                else: t[s + '_diff'] = boot(gg, lambda i: float((X[i] - Y[i]).mean()), nb); t[s + '_ref_mean'] = round(float(Y.mean()), 5)
                t[s + '_auc_sym'] = round(float(auc_sym(X, Y)), 3)
            t['profile_rms_diff'] = boot(gg, lambda i: float(np.sqrt(((p[i, V[x]].mean(0) - p[i, V[y]].mean(0)) ** 2).mean())), nb)
            if f'cnn_{x}' in Z[0].files and (x, y) in PAIRS:
                L = cat(f'cnn_{x}')[j]; ok = np.isfinite(L).all(1); L, h_ = L[ok], gg[ok]
                if len(L) > 1: t['cnn_auc'] = boot(h_, lambda i: auc(L[i, 0], L[i, 1]), nb); t['cnn_paired_win'] = boot(h_, lambda i: float((L[i, 0] > L[i, 1]).mean() + .5 * (L[i, 0] == L[i, 1]).mean()), nb)
            o[key] = t
        o['B_C_ink_profile'] = dict(real=pr.mean(0).round(2).tolist(), **{v: p[:, V[v]].mean(0).round(2).tolist() for v in VERS[1:]}, **{f'corr_{v}_real': boot(g, lambda i: corr(p[i, V[v]].mean(0), pr[i].mean(0)), nb) for v in ('gen', 'gen0', 'tp', 'blank')},
            **{f'corr_{x}_minus_{y}': boot(g, lambda i: corr(p[i, V[x]].mean(0), pr[i].mean(0)) - corr(p[i, V[y]].mean(0), pr[i].mean(0)), nb) for x, y in (('gen', 'gen0'), ('tp', 'blank'))},
            **{f'amp_{v}': boot(g, lambda i: float(p[i, V[v]].mean(0) @ pr[i].mean(0) / max(pr[i].mean(0) @ pr[i].mean(0), 1e-9)), nb) for v in ('gen', 'gen0', 'tp', 'blank')}, ceiling_real_split_half_median_ci=halves(pr, g, np.random.default_rng(1)),
            perunit_sd_real=round(float(pr.std(0).mean()), 2), perunit_sd_gen=round(float(p[:, V['gen']].std(0).mean()), 2))
        R['bins'][b] = o
    if all('mem_idx' in z.files for z in Z):
        mg, mr = cat('mem_gen'), cat('mem_real'); ms = np.concatenate([z['seg'][z['mem_idx']] for z in Z]); mt = np.concatenate([z['st'][z['mem_idx']] for z in Z]); R['D_memorisation'] = dict(control_train_plus_noise_median=round(float(np.median(cat('mem_ctl'))), 4))
        for b in BINS + ('all',):
            j = np.nonzero(mt == b)[0] if b != 'all' else np.arange(len(mt))
            if len(j): R['D_memorisation'][b] = dict(n=int(len(j)), nn_gen_median=round(float(np.median(mg[j])), 4), nn_real_median=round(float(np.median(mr[j])), 4), ratio_gen_over_real=boot(ms[j], lambda i: float(np.median(mg[j][i]) / np.median(mr[j][i])), a.nb), frac_gen_below_real_p05=round(float((mg[j] < np.percentile(mr[j], 5)).mean()), 3))
    json.dump(R, open(a.out, 'w'), indent=1); print('pooled', len(st), 'items', a.out, cg4.md5f(a.out))
if __name__ == '__main__':
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest='cmd', required=True); p = sp.add_parser('rows')
    p.add_argument('--data', required=True); p.add_argument('--ckpt', required=True); p.add_argument('--out', required=True); p.add_argument('--n', type=int, default=150); p.add_argument('--steps', type=int, default=16); p.add_argument('--solver', default='midpoint', choices=['midpoint', 'euler']); p.add_argument('--device', default='cpu')
    p.add_argument('--bs', type=int, default=4); p.add_argument('--mem_q', type=int, default=40); p.add_argument('--cnn_ep', type=int, default=30); p.add_argument('--dry', action='store_true'); p.add_argument('--nwin', type=int, default=0)
    p = sp.add_parser('pool'); p.add_argument('--rows', nargs='+', required=True); p.add_argument('--out', required=True); p.add_argument('--nb', type=int, default=1000)
    a = ap.parse_args(); (rows if a.cmd == 'rows' else pool)(a)

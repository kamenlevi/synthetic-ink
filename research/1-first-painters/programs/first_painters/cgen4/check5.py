"""cgen v5 checks (DESIGN_V5.md; the judge the test rules). Against v4.1: halo r = 20; items only from the held-out fold WITHOUT its inner windows; bootstrap and CNN halves by surface component (>= 1 %, chained); the frozen detector (detector5.py) with its real controls;
C texture, C null and the ink-strength ratios pooled here; B and C also by label resolution (report-only). New commands: real (no generator: items, real-vs-real and control rows), pickw (guidance w on the inner windows, frozen into final_w.pt). rows refuses a checkpoint without w.
v4.1: cg4_v41 (midpoint, 16 steps) and, per item, the window and corner of the letter (letter_win / letter_yx: real, gen, gen0, and the letter of tp) and of the blank spot (spot_win / spot_yx: blank, blank0, paste, tp).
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
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import cg5 as cg4, detector5 as det
from cg5 import NL, BINS
BANDS = [(.5, 1), (1, 2), (2, 4), (4, 8)]; VERS = ('real', 'gen', 'gen0', 'blank', 'blank0', 'blank0t', 'paste', 'tp', 'other', 'ptaper'); PAIRS = (('blank0', 'blank'), ('blank0t', 'blank'), ('paste', 'blank'), ('gen', 'real')); CS = 96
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
def items(V, f, n):
    """the check's items for model f on the held-out windows V: letter d, blank spot b with paste, ptaper and the other spot; no generator"""
    I = []
    for j, ci in enumerate(pick(V, n, np.random.default_rng([7, f]))):
        rng = np.random.default_rng([11, f, ci]); d = V.pos(rng, comp=ci, r=cg4.R_APPLY, mode='own')
        if d is None: continue
        b = V.neg(rng, d=d)
        if b is None: continue
        o = V.blank_for(d['M'], rng, 4000, win=b['wi'])
        if o is None: continue
        i, y, x = o; sl = (slice(y, y + cg4.S), slice(x, x + cg4.S)); b['x'] = np.array(b['x']); b['other'] = np.array(V.sv[i][(slice(None),) + sl]); b['other_T'], b['other_pap'] = cg4.clean_t(V.t[i][sl]), V.pap[i][sl]; b['paste'], b['ptaper'] = det.controls(b['x'], b['other'], d['M']); I.append((ci, d, b))
    return I
def FF(q, x=None, T=None, pap=None, M=None): p = cg4.prep(q['x'] if x is None else x, q['M'] if M is None else M, q['T'] if T is None else T, q['pap'] if pap is None else pap); return p[3] * p[2] + p[1]
def meta_of(V, I): return [(d['st'], V.unit[d['wi']], V.unit[b['wi']], d['win'], ci, d['tmed'], int(d['K'].sum()), int(d['M'].sum()), b['win'], V.src[d['wi']], V.src[b['wi']]) for ci, d, b in I]
def held_out(a, f):
    V = cg4.Pack(a.data, 1 - f, 'eval', a.nwin or None, verify=not a.nwin); J = json.load(open(f'{a.data}/MANIFEST_V5.json')); no = {w for q in J['inner'].values() for w in q['windows']} | {q['win'] for q in J['windows'] if q['fold'] == f}; assert not set(V.names) & no, 'an inner or training window is among the held-out windows'; return V, J
def real(a):
    """real papyrus only: can run, and be filed, before v5 exists"""
    os.makedirs(a.out, exist_ok=True); cv2.setNumThreads(1); Z = {}
    for f in (0, 1):
        V, J = held_out(a, f); I = items(V, f, a.n); sc = []
        for ci, d, b in I: Fb, Fo = FF(b), FF(b, b['other'], np.where(d['M'], 0, b['other_T']).astype(np.uint8), b['other_pap']); sc.append([measure(x, d['M'], d['K'], F)[1] for x, F in ((b['x'], Fb), (b['other'], Fo), (b['paste'], Fb), (b['ptaper'], Fb))])
        m = meta_of(V, I); Z[f] = dict(sc=np.array(sc), st=np.array([q[0] for q in m]), bseg=np.array([q[2] for q in m]), meta=json.dumps(m)); np.savez(f'{a.out}/REAL_{f}.npz', **Z[f], manifest=cg4.md5f(f'{a.data}/MANIFEST_V5.json')); print('model', f, 'items', len(I), flush=True)
    R = {}; U = dict(blank=0, other=1, paste=2, ptaper=3)
    for nm, fs in (('model 0', (0,)), ('model 1', (1,)), ('pooled', (0, 1))):
        R[nm] = det.table(*(np.concatenate([Z[f]['sc'] for f in fs]), U, *(np.concatenate([Z[f][k] for f in fs]) for k in ('st', 'bseg'))), BINS, painted=False)
        for b, q in R[nm].items(): print(f"{nm:8s}{b:7s} n {q['n']:3d} G {q['G']:2d} | " + ' | '.join(f'{v} {q[v][0]:.3f} [{q[v][1]:.3f},{q[v][2]:.3f}]' for v in ('other', 'paste', 'ptaper')) + f" | controls {'ok' if all(q[v][1] > det.BAR[v] for v in det.BAR) else 'MISSED'} | real vs real {'meets' if q['other'][1] <= .5 and q['other'][0] <= .55 else 'misses'} the veto bar", flush=True)
    json.dump(dict(rows=R, detector_md5=cg4.md5f(det.__file__), check_md5=cg4.md5f(os.path.abspath(__file__)), cg5_md5=cg4.md5f(cg4.__file__), manifest_md5=cg4.md5f(f'{a.data}/MANIFEST_V5.json'), n=a.n, dry=bool(a.nwin)), open(f'{a.out}/REAL_ROWS.json', 'w'), indent=1)
GRID = tuple(cg4.CFG['w_grid']); BAR_W = cg4.CFG['w_bar']
def choose(E):
    """E: w -> [new-spot effect mid + strong, lo, hi]. w = 1 if its CI already lies inside the ink bar [.7, 1.3]; else the w whose point is nearest 1, ties to the smaller w"""
    v = E[1]
    if v[1] is not None and v[1] >= BAR_W[0] and v[2] <= BAR_W[1]: return 1, 'w = 1 is within the bar'
    w = min(GRID, key=lambda w: (round(abs(E[w][0] - 1), 3), w)); return w, 'nearest to 1' + (' (at the grid edge)' if w == max(GRID) else '')
def pickw(a):
    """CT statistics only, inner windows of the model's own fold only; the held-out fold is not opened"""
    import torch
    torch.set_num_threads(6 if a.device == 'cpu' else 2); cv2.setNumThreads(1); net, ck = cg4.load(a.ckpt, a.device); f = ck['cfg']['fold']; t0 = time.time(); J = json.load(open(f'{a.data}/MANIFEST_V5.json')); assert a.dry or ck['step'] == ck['cfg']['steps']; P = cg4.Pack(a.data, f, 'inner', a.nwin or None, verify=not a.nwin); assert set(P.names) <= set(J['inner'][str(f)]['windows']) and not set(P.names) & set(ck['cfg']['wins'])
    I = cg4.ink_items(P, a.n, seed=22); st = np.array([d['st'] for _, d, _ in I]); g = np.array([P.unit[d['wi']] for _, d, _ in I]); j = cg4.ink_jobs(I, 0); pr = lambda X: np.array([cg4.prof(x, d['K']) for x, (_, d, _) in zip(X, I)]); k = dict(steps=a.steps); R = pr([d['x'] for _, d, _ in I]); G0, B0 = (pr(cg4.paint(net, j[n], a.device, a.bs, w=1, **k)) for n in ('gen0', 'blank0')); C = {}
    for w in GRID:
        G, T = (pr(cg4.paint(net, j[n], a.device, a.bs, w=w, **k)) for n in ('gen', 'tp')); C[w] = {b: dict(n=len(q), G=len(set(g[q])), **cg4.ink_effect(*[x[q] for x in (R, G, G0, B0, T)], g[q], 1000)) for b, q in (('mid', np.flatnonzero(st == 'mid')), ('strong', np.flatnonzero(st == 'strong')), ('both', np.arange(len(st)))) if len(q) > 1}; print('w', w, json.dumps(C[w]), f'{time.time() - t0:.0f}s', flush=True)
    w, why = choose({q: C[q]['both']['new spot'] for q in GRID}); ck.update(w=float(w), w_record=dict(w=w, why=why, curve=C, grid=GRID, items=len(I), inner_list_md5=J['inner'][str(f)]['list_md5'], inner_skipped=cg4.CFG['inner_skip'], windows=sorted(set(d['win'] for _, d, _ in I)), source_ckpt_md5=cg4.md5f(a.ckpt), steps=a.steps, dry=a.dry)); torch.save(ck, a.out); json.dump(ck['w_record'], open(a.out.replace('.pt', '.json'), 'w'), indent=1); print('CHOSEN w', w, why, a.out, cg4.md5f(a.out), flush=True)
def rows(a):
    import torch
    t0 = time.time(); os.makedirs(a.out, exist_ok=True); torch.set_num_threads(6 if a.device == 'cpu' else 2); cv2.setNumThreads(1); net, ck = cg4.load(a.ckpt, a.device); f = ck['cfg']['fold']
    if not a.dry: assert ck['step'] == ck['cfg']['steps'], f"checkpoint at step {ck['step']}, planned {ck['cfg']['steps']}: not evaluated"
    assert 'w' in ck and ck['w_record']['w'] == net.w and (a.dry or not ck['w_record']['dry']), 'w is not frozen in this checkpoint: run pickw first'; V, J = held_out(a, f); assert not set(V.names) & set(ck['cfg']['wins']), 'LEAK: held-out window in the training set'; assert ck['cfg']['manifest_md5'] == cg4.md5f(f'{a.data}/MANIFEST_V5.json') and ck['cfg']['cfg5_md5'] == cg4.CFG_MD5
    I = items(V, f, a.n); rp = f'{a.data}/REAL_{f}.npz'; PT = {k: [] for k in ('gen', 'gen0', 'blank0', 'tp')}; MM = []
    same_items = os.path.exists(rp) and json.loads(str(np.load(rp)['meta'])) == json.loads(json.dumps(meta_of(V, I))); print('items are those of the filed real rows:', same_items, flush=True)
    print('items', len(I), {b: sum(d['st'] == b for _, d, _ in I) for b in BINS}, f'{time.time() - t0:.0f}s', flush=True); PR, SCV, meta, ex, qg, qr, wn = [], [], [], [], [], [], []; CR = {v: [] for p in PAIRS for v in p}; CM = []; same = True
    for s in range(0, len(I), a.bs):
        B = I[s:s + a.bs]; jobs = []                                                              # (x, M, T, pap, seed)
        for ci, d, b in B:
            T0 = np.where(d['M'], 0, d['T']).astype(np.uint8); jobs += [(d['x'], d['M'], d['T'], d['pap'], 100000 + ci), (d['x'], d['M'], T0, d['pap'], 200000 + ci), (b['x'], b['M'], b['T'], b['pap'], 300000 + ci), (b['x'], b['M'], np.maximum(b['T'], b['Tsrc']), b['pap'], 400000 + ci)]
        g = cg4.generate(net, *[[q[k] for q in jobs] for k in (0, 1, 2, 4)], steps=a.steps, paps=[q[3] for q in jobs], device=a.device, solver=a.solver)
        j2 = jobs[2::4]; gt = cg4.generate(net, *[[q[k] for q in j2] for k in (0, 1, 2, 4)], steps=a.steps, paps=[q[3] for q in j2], device=a.device, taper=4, solver=a.solver)
        for k, (ci, d, b) in enumerate(B):
            G = g[4 * k:4 * k + 4]; same &= all(np.array_equal(o[:, ~d['M']], x[:, ~d['M']]) for o, x in zip([*G, gt[k]], (d['x'], d['x'], b['x'], b['x'], b['x'])))
            Fd, Fb = FF(d), FF(b); Fo = FF(b, b['other'], np.where(d['M'], 0, b['other_T']).astype(np.uint8), b['other_pap'])
            m = [measure(x, d['M'], d['K'], F) for x, F in ((d['x'], Fd), (G[0], Fd), (G[1], Fd), (b['x'], Fb), (G[2], Fb), (gt[k], Fb), (b['paste'], Fb), (G[3], Fb), (b['other'], Fo), (b['ptaper'], Fb))]
            for v, x in (('real', d['x']), ('gen', G[0]), ('blank', b['x']), ('blank0', G[2]), ('blank0t', gt[k]), ('paste', b['paste'])): CR[v].append(np.array(crop96(x, d['M'])[0]))
            [PT[n].append(x[:, d['M']]) for n, x in zip(PT, G)]; MM.append(np.packbits(d['M']))
            CM.append(crop96(d['x'], d['M'])[1]); PR.append([q[0] for q in m]); SCV.append([q[1] for q in m])
            meta += meta_of(V, [(ci, d, b)]); wn.append((d['win'], d['y0'], d['x0'], b['win'], b['y0'], b['x0'])); qg.append(patch_at(G[0], d['K'])); qr.append(patch_at(d['x'], d['K']))
            if len(ex) < 24 and (s // a.bs) % max(1, len(I) // a.bs // 12) == 0: ex.append(np.stack([d['x'], G[0], G[1], b['x'], G[2], gt[k], b['paste'], G[3], np.repeat((d['K'] * 1 + d['M'] * 1)[None], NL, 0).astype(np.uint8)]))
        print(f'{s + len(B)}/{len(I)} {time.time() - t0:.0f}s', flush=True)
    assert same, 'visible voxels changed'; st = np.array([m[0] for m in meta]); r = np.random.default_rng(5); sel = np.concatenate([r.permutation(np.nonzero(st == b)[0])[:a.mem_q] for b in BINS]).astype(int); mem = {}
    cn = {}
    for x, y in PAIRS:
        w = np.array([m[2] if y == 'blank' else m[1] for m in meta]); cn[f'cnn_{x}'] = disc(CR[x], CR[y], CM, w, a.device, a.cnn_ep); print('cnn', x, f'{time.time() - t0:.0f}s', flush=True)
    del V, CR; Tn = cg4.Pack(a.data, f, 'train', a.nwin or None); assert set(Tn.names) <= set(ck['cfg']['wins']) or a.dry
    if len(sel):
        ctl = []
        for c in r.choice(len(Tn.comps), min(10, len(Tn.comps)), replace=False):
            d = Tn.pos(np.random.default_rng([13, int(c)]), comp=int(c), r=8, mode='own')
            if d is not None: p = patch_at(d['x'], d['K']); ctl.append(p + r.standard_normal(p.shape).astype(np.float32) * .3 * p.std())
        D = nn_dist([qg[i] for i in sel] + [qr[i] for i in sel] + ctl, Tn, a.device); n = len(sel); mem = dict(mem_idx=sel, mem_gen=D[:n], mem_real=D[n:2 * n], mem_ctl=D[2 * n:])
    np.savez(f'{a.out}/ROWS_{f}.npz', prof=np.array(PR), sc=np.array(SCV), st=st, seg=np.array([m[1] for m in meta]), bseg=np.array([m[2] for m in meta]), meta=json.dumps(meta), fold=f, dry=a.dry, ckpt_md5=cg4.md5f(a.ckpt), ckpt_step=ck['step'], gen_steps=a.steps, solver=a.solver, cg4_md5=cg4.md5f(cg4.__file__), letter_win=np.array([q[0] for q in wn]), letter_yx=np.array([q[1:3] for q in wn]), spot_win=np.array([q[3] for q in wn]), spot_yx=np.array([q[4:] for q in wn]), labels=np.array([m[9] for m in meta]), same_items_as_filed_real_rows=same_items, w=net.w, detector_md5=cg4.md5f(det.__file__), manifest_md5=cg4.md5f(f'{a.data}/MANIFEST_V5.json'), check_md5=cg4.md5f(os.path.abspath(__file__)), **cn, **mem)
    np.savez_compressed(f'{a.out}/PAINT_{f}.npz', M=np.array(MM), n=np.array([x.shape[1] for x in PT['gen']]), **{k: np.concatenate(v, 1) for k, v in PT.items()}); np.savez_compressed(f'{a.out}/EX_{f}.npz', ex=np.array(ex)); print(f'ROWS_{f}.npz', len(meta), 'items,', f'{time.time() - t0:.0f}s', flush=True)
def spots(d, f):
    """places of the inner letters and their blank spots: random numbers, masks and the spot search must agree with the Mac"""
    return [[c, d_['win'], d_['y0'], d_['x0'], int(d_['M'].sum()), b['win'], b['y0'], b['x0']] for c, d_, b in cg4.ink_items(cg4.Pack(d, f, 'inner'), 24)]
def selftest(a):
    """on the target device, before training: random weights (moved off zero), inner windows only. Repeats are byte-identical; nothing outside the hidden region changes; w leaves spots without ink alone and changes spots with ink; one training step runs and the loss falls"""
    import torch
    cuda = a.device == 'cuda'; torch.manual_seed(0); net = cg4.build().to(a.device)
    with torch.no_grad(): [p.add_(torch.randn_like(p) * .02) for p in net.parameters()]
    P = cg4.Pack(a.data, a.fold, 'inner', 3); pr = cg4.prior_fit(P, n=50); net.prior = torch.from_numpy(pr['L']).to(a.device); net.w = 1.0; net.eval(); I = cg4.ink_items(P, 2, bins=BINS); j = cg4.ink_jobs(I, 0); J = j['gen'] + j['blank0']; g = lambda w: cg4.paint(net, J, a.device, 4, w=w, steps=2); A, B, C = g(1), g(1), g(2); eq = lambda x, y: [bool(np.array_equal(p, q)) for p, q in zip(x, y)]; n = len(I)
    R = dict(repeat=all(eq(A, B)), outside_unchanged=all(np.array_equal(x[:, ~q[1]], q[0][:, ~q[1]]) for x, q in zip(A + C, J + J)), w_leaves_blank=all(eq(A[n:], C[n:])), w_changes_ink=not any(eq(A[:n], C[:n])), device=torch.cuda.get_device_name(0) if cuda else a.device)
    rf = f'{a.data}/REF5.json'; R['same_spots_as_on_the_mac'] = json.load(open(rf))[str(a.fold)] == spots(a.data, a.fold) if os.path.exists(rf) else None
    net.train(); opt = torch.optim.AdamW(net.parameters(), 1e-3); c, y, m, _ = (torch.utils.data.default_collate([P.item([1, 2, i]) for i in range(2)])); c, y, m = (q.to(a.device) for q in (c, y, m)); L = []
    for _ in range(6): v = net(y * 0, torch.full((2,), .5, device=a.device), c); l = (((v - y) ** 2) * (m > 0)).mean(); opt.zero_grad(); l.backward(); opt.step(); L.append(l.item())
    R.update(loss=[round(q, 3) for q in L], loss_falls=L[-1] < L[0]); ok = all(R[k] for k in ('repeat', 'outside_unchanged', 'w_leaves_blank', 'w_changes_ink', 'loss_falls')) and R['same_spots_as_on_the_mac'] is not False; print('SELFTEST', 'PASS' if ok else 'FAIL', json.dumps(R), flush=True); sys.exit(0 if ok else 5)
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
    D = det.table(sc, V, st, bseg, BINS, nb=a.nb); R['A_detector'] = D; R['w'] = [float(z['w']) for z in Z]; R['detector_md5'] = sorted({str(z['detector_md5']) for z in Z}); lb = cat('labels'); R['by_label_resolution_report_only'] = {}
    def extra(j):
        p, q, g = prof[j], sc[j], seg[j]; T = {}
        if len(j) < 2: return None
        for s in SC:
            if 'band' in s or s == 'ring_grad': T[s + '_ratio'] = boot(g, lambda i: float(np.exp(np.mean(np.log(q[i, V['tp'], S[s]] + 1e-6) - np.log(q[i, V['real'], S[s]] + 1e-6)))), a.nb)
        T['corr_tp_minus_blank0'] = boot(g, lambda i: corr(p[i, V['tp']].mean(0), p[i, V['real']].mean(0)) - corr(p[i, V['blank0']].mean(0), p[i, V['real']].mean(0)), a.nb); return T, cg4.ink_effect(*[p[:, V[v]] for v in ('real', 'gen', 'gen0', 'blank0', 'tp')], g, 2 * a.nb)
    for b in BINS + ('all',):
        j = np.nonzero(st == b)[0] if b != 'all' else np.arange(len(st)); e = extra(j)
        if e: R['bins'][b]['C_planted_vs_real'], R['bins'][b]['ink_effect'] = e
        for l in ('D1', 'fresh'):
            k = j[lb[j] == l]; amp = lambda v: boot(seg[k], lambda i: float(prof[k][i, V[v]].mean(0) @ prof[k][i, V['real']].mean(0) / max(prof[k][i, V['real']].mean(0) @ prof[k][i, V['real']].mean(0), 1e-9)), a.nb); R['by_label_resolution_report_only'][f'{b}|{l}'] = dict(n=int(len(k)), G=len(set(seg[k])), **(dict(amp_in_place=amp('gen'), amp_new_spot=amp('tp'), band1_2_in_place=boot(seg[k], lambda i: float(np.exp(np.mean(np.log(sc[k][i, V['gen'], S['band1-2']] + 1e-6) - np.log(sc[k][i, V['real'], S['band1-2']] + 1e-6)))), a.nb)) if len(k) > 1 else {}))
    if all('mem_idx' in z.files for z in Z):
        mg, mr = cat('mem_gen'), cat('mem_real'); ms = np.concatenate([z['seg'][z['mem_idx']] for z in Z]); mt = np.concatenate([z['st'][z['mem_idx']] for z in Z]); R['D_memorisation'] = dict(control_train_plus_noise_median=round(float(np.median(cat('mem_ctl'))), 4))
        for b in BINS + ('all',):
            j = np.nonzero(mt == b)[0] if b != 'all' else np.arange(len(mt))
            if len(j): R['D_memorisation'][b] = dict(n=int(len(j)), nn_gen_median=round(float(np.median(mg[j])), 4), nn_real_median=round(float(np.median(mr[j])), 4), ratio_gen_over_real=boot(ms[j], lambda i: float(np.median(mg[j][i]) / np.median(mr[j][i])), a.nb), frac_gen_below_real_p05=round(float((mg[j] < np.percentile(mr[j], 5)).mean()), 3))
    json.dump(R, open(a.out, 'w'), indent=1); print('pooled', len(st), 'items', a.out, cg4.md5f(a.out))
if __name__ == '__main__':
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest='cmd', required=True); p = sp.add_parser('selftest'); p.add_argument('--data', required=True); p.add_argument('--fold', type=int, required=True); p.add_argument('--device', default='cpu')
    p = sp.add_parser('rows')
    p.add_argument('--data', required=True); p.add_argument('--ckpt', required=True); p.add_argument('--out', required=True); p.add_argument('--n', type=int, default=150); p.add_argument('--steps', type=int, default=16); p.add_argument('--solver', default='midpoint', choices=['midpoint', 'euler']); p.add_argument('--device', default='cpu')
    p.add_argument('--bs', type=int, default=4); p.add_argument('--mem_q', type=int, default=40); p.add_argument('--cnn_ep', type=int, default=30); p.add_argument('--dry', action='store_true'); p.add_argument('--nwin', type=int, default=0)
    p = sp.add_parser('real'); p.add_argument('--data', required=True); p.add_argument('--out', required=True); p.add_argument('--n', type=int, default=150); p.add_argument('--nwin', type=int, default=0)
    p = sp.add_parser('pickw'); p.add_argument('--data', required=True); p.add_argument('--ckpt', required=True); p.add_argument('--out', required=True); p.add_argument('--n', type=int, default=cg4.CFG['w_letters']); p.add_argument('--steps', type=int, default=cg4.CFG['sampler_steps']); p.add_argument('--device', default='cpu'); p.add_argument('--bs', type=int, default=8); p.add_argument('--dry', action='store_true'); p.add_argument('--nwin', type=int, default=0)
    p = sp.add_parser('pool'); p.add_argument('--rows', nargs='+', required=True); p.add_argument('--out', required=True); p.add_argument('--nb', type=int, default=1000)
    a = ap.parse_args(); dict(rows=rows, pool=pool, real=real, pickw=pickw, selftest=selftest)[a.cmd](a)

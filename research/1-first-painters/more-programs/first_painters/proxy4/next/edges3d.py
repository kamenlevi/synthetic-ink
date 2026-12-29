"""TILE EDGES AND BLANKED AREAS: how much do they move a trained 3D reader's scores? (PF0_EDGES.md.) LABEL-FREE: no truth, no letter, no ink score is read or printed; only differences between two runs of the same reader on the same papyrus.
Readers: the 4 real-label readers RP 1B (RP_SEAL), windows: up to 24 of 0814 from 1A's training half (never in 1B's training list) whose middle tile is over 60 % papyrus, drawn by seed 9301. Reference = the middle 576 x 576 tile of the window, whole. All other runs give the same pixels in another tile or with blanked parts.
  MOVED   the tile starts 224 px further right and down        WHOLE  the 1024 window in one pass      SMALL  a 320 tile
  BLANK z / m / k, light / middle / heavy: shapes of protected areas cut from ALLOW.npz (0211, positions only), known share 60-90, 30-60, 10-30 %; blanked px set to 0 (z), to the tile's own mean of its known px per layer (m), or mean fill AND the reader's two whole-crop normalisations taken over known px only (k)
  FROZEN    both normalisations use fixed numbers (mean and variance per channel, averaged over the reference tiles of all windows), so no px depends on the rest of its tile: FROZEN MOVED, FROZEN SMALL, FROZEN BLANK m, each against the frozen reference; 'FROZEN against usual' is report-only (how far the remedy changes the reader; whether it still reads ink needs its own filing)
UNIT: scores smoothed and ranked among the tile's shared papyrus px, for BLANK lines among those at least 64 px from a blank px (0..1), then averaged over disks of radius 16 px (letter-stroke size), up to 40 a tile, at least 64 px from any blank px and from the tile's edge.
PRINTED per line: rms of the disk differences (DECIDES), mean, 95 % of |difference|. BAR filed before: FINE = rms <= .02 and |mean| <= .005. Beside: disks 24 to 64 px from a blank px.
"""
import argparse, json, os, sys, time; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import cv2, numpy as np, fam3d as F, away_spots as AS; from scipy import ndimage as ndi
T3, A = F.T3, F.A; cg5 = AS.cg5; T = 576; O0 = 224; SH = (('light', .6, .9), ('middle', .3, .6), ('heavy', .1, .3))
def stop(x): sys.exit('REFUSED: ' + x)
def shapes(f, rng, n):
    """n known-masks of T x T per class from 0211's protected-area mask, positions only"""
    Z = np.load(f); names = sorted(k for k in Z.files if not k.endswith('_x')); R = {s[0]: [] for s in SH}; I = {}
    for _ in range(20000):
        k = names[rng.integers(len(names))]; I.setdefault(k, Z[k].astype(bool)); a = I[k]
        if min(a.shape) <= T: continue
        y, x = rng.integers(a.shape[0] - T), rng.integers(a.shape[1] - T); m = a[y:y + T, x:x + T]; s = m.mean()
        for c, lo, hi in SH:
            if lo <= s < hi and len(R[c]) < n: R[c].append(m.copy())
        if all(len(v) == n for v in R.values()): return R
    stop('too few shapes')
class Known:
    """inside: every InstanceNorm3d takes mean and variance over known px only"""
    def __init__(s, net, known): s.n, s.k = net, known
    def __enter__(s):
        import torch; s.h = []
        for m in s.n.modules():
            if isinstance(m, torch.nn.InstanceNorm3d):
                def f(x, m=m):
                    w = torch.nn.functional.adaptive_avg_pool2d(torch.from_numpy(s.k.astype(np.float32))[None, None].to(x.device), x.shape[-2:]); w = (w > .5).float()[:, :, None]; c = w.sum() * x.shape[2]; mu = (x * w).sum((2, 3, 4), keepdim=True) / c; v = ((x - mu) ** 2 * w).sum((2, 3, 4), keepdim=True) / c; y = (x - mu) / (v + m.eps).sqrt(); return y if m.weight is None else y * m.weight[None, :, None, None, None] + m.bias[None, :, None, None, None]
                s.h.append((m, m.forward)); m.forward = f
        s.h or stop('no InstanceNorm3d found')
    def __exit__(s, *a): [setattr(m, 'forward', f) for m, f in s.h]
class Frozen:
    """inside: every InstanceNorm3d uses given statistics; with none given it records each call's own"""
    def __init__(s, net, stats=None): s.n, s.st, s.rec = net, stats, []
    def __enter__(s):
        import torch; s.h = []; i = 0
        for m in s.n.modules():
            if isinstance(m, torch.nn.InstanceNorm3d):
                def f(x, m=m, i=i):
                    if s.st is None: mu, v = x.mean((2, 3, 4), keepdim=True), x.var((2, 3, 4), unbiased=False, keepdim=True); s.rec.append((i, mu.cpu(), v.cpu()))
                    else: mu, v = (q.to(x.device) for q in s.st[i])
                    y = (x - mu) / (v + m.eps).sqrt(); return y if m.weight is None else y * m.weight[None, :, None, None, None] + m.bias[None, :, None, None, None]
                s.h.append((m, m.forward)); m.forward = f; i += 1
        return s
    def __exit__(s, *a): [setattr(m, 'forward', f) for m, f in s.h]
    def mean(s): n = max(i for i, *_ in s.rec) + 1; return [tuple(sum(q[k] for q in s.rec if q[0] == i) / sum(q[0] == i for q in s.rec) for k in (1, 2)) for i in range(n)]
def disks(ok, rng, n=40, r=16):
    """centres of up to n disks of radius r, wholly on ok px, not overlapping"""
    D = ndi.distance_transform_edt(np.pad(ok, 1))[1:-1, 1:-1]; c = np.argwhere(D > r); c = c[rng.permutation(len(c))]; P = []
    for y, x in c:
        if all((y - a) ** 2 + (x - b) ** 2 > 4 * r * r for a, b in P): P.append((y, x))
        if len(P) == n: break
    return P
def main():
    p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'weights', 'seal', 'allow', 'out')]; p.add_argument('--device', required=True, choices=['cpu', 'mps']); p.add_argument('--go'); p.add_argument('--dry', action='store_true'); a = p.parse_args(); a.device != 'mps' or a.go and os.path.exists(a.go) or stop('no gpuq grant'); os.path.exists(a.out) and stop('output exists'); Z = json.load(open(a.seal)); SP = json.load(open(a.split)); A.md5f(a.split) == Z['split'] or stop('other split'); NW = [n for n in Z['weights'] if '__1B__' in n]; NW = NW[:1] if a.dry else NW
    import torch; torch.set_num_threads(4); cv2.setNumThreads(1); cg, px, a2, run = A.frozen(); T3.stem3.add(px, a2); T3.stem3.full_precision(); PK = {f: cg5.Pack(a.pack, f, 'train') for f in (0, 1)}; own = set(SP['cells']['1B']['train']); W = [(f, w) for f, P in PK.items() for w in range(len(P.names)) if P.w[w]['sample'] == 'PHerc0814' and P.names[w] in SP['cells']['1A']['train']]; any(PK[f].names[w] in own for f, w in W) and stop("a window of 1B's training"); rng = np.random.default_rng(9301); W = [W[i] for i in rng.permutation(len(W))]; W = [q for q in W if np.asarray(PK[q[0]].pap[q[1]]).astype(bool)[O0:O0 + T, O0:O0 + T].mean() > .6][:2 if a.dry else 24]; len(W) >= (2 if a.dry else 18) or stop(f'only {len(W)} windows'); S = shapes(a.allow, rng, len(W)); disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (33, 33)).astype(bool); R = {}; print(len(W), 'windows,', len(NW), 'readers', flush=True)
    for n in NW:
        A.md5f(f'{a.weights}/{n}.pt') == Z['weights'][n] or stop(f'{n} is not the sealed weight'); m = px.build_net(a2.NETS[T3.NET]); m.load_state_dict(torch.load(f'{a.weights}/{n}.pt', map_location='cpu')); m = m.to(a.device).eval()
        def go(v, st):
            with torch.no_grad(): return torch.sigmoid(m(torch.from_numpy(((v.astype(np.float32) - st[0]) / st[1])[None]).to(a.device)))[0].float().cpu().numpy()
        with Frozen(m) as rec:
            for i, (f, w) in enumerate(W):
                v = np.array(PK[f].sv[w])[:, O0:O0 + T, O0:O0 + T]; P0 = np.asarray(PK[f].pap[w]).astype(bool)[O0:O0 + T, O0:O0 + T]; x = go(v, (float(v[:, P0].mean()), float(v[:, P0].std())))
                if i == 0: first = x
        fz = rec.mean()
        for i, (f, w) in enumerate(W):
            V = np.array(PK[f].sv[w]); pap = np.asarray(PK[f].pap[w]).astype(bool); s = (slice(O0, O0 + T),) * 2; v = V[(slice(None),) + s]; P0 = pap[s]; st0 = (float(v[:, P0].mean()), float(v[:, P0].std())); ref = go(v, st0); r2 = np.random.default_rng([9302, i]); edge = np.zeros((T, T), bool); edge[64:-64, 64:-64] = 1
            def put(line, o, ok, near=None, base=ref):
                rk = lambda q: (lambda z: np.searchsorted(np.sort(z[ok]), z) / ok.sum())(px.smooth(q)); A_, B_ = rk(base), rk(o)
                for t, z in (('far', ok), ('near', near)):
                    if z is None: continue
                    for y, x in disks(z, r2): q = (slice(y - 16, y + 17), slice(x - 16, x + 17)); R.setdefault(line, {}).setdefault(t, []).append((i, NW.index(n), float((B_[q] - A_[q])[disc].mean())))
            b = np.full((T, T), np.nan, np.float32); b[O0:, O0:] = go(V[:, 2 * O0:2 * O0 + T, 2 * O0:2 * O0 + T], st0)[:T - O0, :T - O0]; k = P0 & edge; k[:O0 + 64] = 0; k[:, :O0 + 64] = 0; put('MOVED', np.nan_to_num(b), k); put('WHOLE 1024', go(V, st0)[s], P0 & edge); c = np.zeros((T, T), np.float32); c[128:448, 128:448] = go(v[:, 128:448, 128:448], st0); k = P0.copy(); k[:192] = 0; k[384:] = 0; k[:, :192] = 0; k[:, 384:] = 0; put('SMALL 320', c, k); i == 0 and (np.abs(first - ref).max() < 1e-4 or stop('my normalisation is not the reader\'s own'))
            with Frozen(m, fz):
                fr = go(v, st0); put('FROZEN against usual', fr, P0 & edge); b[:] = np.nan; b[O0:, O0:] = go(V[:, 2 * O0:2 * O0 + T, 2 * O0:2 * O0 + T], st0)[:T - O0, :T - O0]; k2 = P0 & edge; k2[:O0 + 64] = 0; k2[:, :O0 + 64] = 0; put('FROZEN MOVED', np.nan_to_num(b), k2, None, fr); c[:] = 0; c[128:448, 128:448] = go(v[:, 128:448, 128:448], st0); put('FROZEN SMALL 320', c, k, None, fr)
            for cl, *_ in SH:
                K = S[cl][i]; kp = K & P0
                if kp.sum() < 4000: continue
                d = ndi.distance_transform_edt(K); st = (float(v[:, kp].mean()), float(v[:, kp].std())); z = v.copy(); z[:, ~K] = 0; mu = v.copy().astype(np.float32); mu[:, ~K] = v[:, kp].mean(1)[:, None]; far, near = kp & edge & (d >= 64), kp & edge & (d >= 24) & (d < 64)
                if far.sum() < 4000: continue
                for t, q in (('z', z), ('m', mu)): o = go(q, st); put2(R, f'BLANK {t} {cl}', ref, o, kp & edge, far, near, i, NW.index(n), px, disc, r2)
                with Known(m, K): o = go(mu, st)
                put2(R, f'BLANK k {cl}', ref, o, kp & edge, far, near, i, NW.index(n), px, disc, r2)
                with Frozen(m, fz): o = go(mu, st0)
                put2(R, f'FROZEN BLANK m {cl}', fr, o, kp & edge, far, near, i, NW.index(n), px, disc, r2)
        print('read', n, flush=True)
    J = {}
    for l, D in R.items():
        for t, q in D.items():
            x = np.array([e[2] for e in q]); g = np.array([e[0] for e in q]); rms = float(np.sqrt((x ** 2).mean())); B = [np.sqrt((np.concatenate([x[g == u] for u in np.random.default_rng([9303, j]).choice(np.unique(g), len(np.unique(g)))]) ** 2).mean()) for j in range(400)]; J[f'{l} | {t}'] = dict(disks=len(x), windows=len(set(g)), rms=rms, rms95=np.percentile(B, [2.5, 97.5]).tolist(), mean=float(x.mean()), q95=float(np.quantile(abs(x), .95)), fine=bool(rms <= .02 and abs(x.mean()) <= .005)); e = J[f'{l} | {t}']; print(f"{l:22s} {t:4s} {e['disks']:5d} disks, {e['windows']:2d} windows: rms {rms:.4f} [{e['rms95'][0]:.4f}, {e['rms95'][1]:.4f}], mean {e['mean']:+.4f}, 95 % under {e['q95']:.3f}{('  FINE' if e['fine'] else '  NOT FINE') if t == 'far' else ''}")
    json.dump(dict(lines=J, dry=a.dry, code=A.md5f(os.path.abspath(__file__)), seal=A.md5f(a.seal)), open(a.out, 'w'), indent=1)
def put2(R, line, ref, o, shared, far, near, i, j, px, disc, r2):
    rk = lambda q: (lambda z: np.searchsorted(np.sort(z[far]), z) / far.sum())(px.smooth(q)); A_, B_ = rk(ref), rk(o)          # the scale is the px far from blanks, so that disturbed px next to a blank don't move everybody's rank
    for t, z in (('far', far), ('near', near)):
        for y, x in disks(z, r2): q = (slice(y - 16, y + 17), slice(x - 16, x + 17)); R.setdefault(line, {}).setdefault(t, []).append((i, j, float((B_[q] - A_[q])[disc].mean())))
if __name__ == '__main__': main()

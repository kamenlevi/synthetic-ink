"""ONE SET OF NORMALISATION NUMBERS PER REGION: does a spot's score hold when the region changes? (PF0_REGION.md; the checker, 17 Dec 19:28 point 4.) LABEL-FREE, as edges3d.py: no truth, letter or ink score is read or printed.
The reader's numbers for a region = mean and variance per channel of each InstanceNorm3d over the region's known papyrus-side px, plus the region's own centre and scale of the CT values. Every px of the region is then scored with them, so tiles no longer matter (EDGES.txt: .0000).
Reference region = the whole 1024 window. Same 4 readers RP 1B and 24 windows of 0814 as EDGES. The same spots under the numbers of
  HALF      the left half and the right half of the window (each judged on its own side)
  CORNER    the upper left and the lower right 768 x 768 (judged on their shared middle), AGAINST EACH OTHER: two regions that overlap by 44 %
  BLANK     the whole window with protected shapes of 0211 blanked (known share light 60-90, middle 30-60, heavy 10-30 %): filled with the known px' mean, numbers over known px only
  PLACE     numbers averaged over all the drawn windows of the same place (report-only; places with 2 or more windows)
UNIT, disks, bar as EDGES: rank among shared px at least 64 px from a blank or the region's edge, disks of radius 16 px; FINE = rms <= .02 and |mean| <= .005. HALF, CORNER and the three BLANK lines decide (a BLANK line with fewer than 10 windows is report-only).
"""
import argparse, json, os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import cv2, numpy as np, edges3d as E; from scipy import ndimage as ndi; from scipy import stats as ss
T3, A, cg5, stop, HW = E.T3, E.A, E.cg5, E.stop, 1024; SH = E.SH
TL = 320          # tile side; memory about 3 GB instead of 30 for a whole 1024 window
def tiler(h, w, T=None):
    """tiles with at least 64 px of context at every cut, and the part each one owns: every px owned once"""
    T = T or TL
    def ax(D):
        if D <= T: return [(0, D, 0, D)]
        s = list(range(0, D - T, T - 128)) + [D - T]; c = [0] + [b + 64 for b in s[1:]] + [D]; return [(a, a + T, c[k], c[k + 1]) for k, a in enumerate(s)]
    return [(y, x) for y in ax(h) for x in ax(w)]
class Rec:
    """one InstanceNorm3d layer (number L) at a time: sums over known px OWNED by each tile; the layers before it run with their final numbers"""
    def __init__(s, net, done): s.n, s.d, s.S = net, done, [0., 0., 0.]
    def __enter__(s):
        import torch; s.h = []; i = 0
        for m in s.n.modules():
            if isinstance(m, torch.nn.InstanceNorm3d):
                def f(x, m=m, i=i):
                    if i == len(s.d): w = torch.nn.functional.adaptive_avg_pool2d(torch.from_numpy(s.k.astype(np.float32))[None, None].to(x.device), x.shape[-2:]); w = (w > .5).float()[:, :, None]; s.S[0] += float(w.sum()) * x.shape[2]; s.S[1] = s.S[1] + (x * w).sum((2, 3, 4), keepdim=True).cpu().double(); s.S[2] = s.S[2] + (x ** 2 * w).sum((2, 3, 4), keepdim=True).cpu().double()
                    mu, v = (q.to(x.device) for q in s.d[i]) if i < len(s.d) else (x.mean((2, 3, 4), keepdim=True), x.var((2, 3, 4), unbiased=False, keepdim=True)); y = (x - mu) / (v + m.eps).sqrt(); return y if m.weight is None else y * m.weight[None, :, None, None, None] + m.bias[None, :, None, None, None]
                s.h.append((m, m.forward)); m.forward = f; i += 1
        s.L = i; return s
    def __exit__(s, *a): [setattr(m, 'forward', f) for m, f in s.h]
    def value(s): c, a, b = s.S; mu = a / c; return mu.float(), (b / c - mu ** 2).clamp_min(0).float()
def tiled_numbers(m, run, v, k, st, T=None):
    """the numbers one pass over the whole region would give, layer after layer, tile by tile"""
    done = []
    while True:
        with Rec(m, done) as r:
            if len(done) == r.L: return done
            for (y0, y1, a, b), (x0, x1, c, d) in tiler(*k.shape, T): own = np.zeros((y1 - y0, x1 - x0), bool); own[a - y0:b - y0, c - x0:d - x0] = 1; r.k = own & k[y0:y1, x0:x1]; r.k.any() and run(v[:, y0:y1, x0:x1], st)
        done.append(r.value())
def tiled_scores(m, run, v, q, T=None):
    o = np.empty(v.shape[1:], np.float32)
    with E.Frozen(m, q[1]):
        for (y0, y1, a, b), (x0, x1, c, d) in tiler(*o.shape, T): o[a:b, c:d] = run(v[:, y0:y1, x0:x1], q[0])[a - y0:b - y0, c - x0:d - x0]
    return o
def shapes(f, rng, n):
    """known masks of 1024 x 1024 per class, positions only"""
    Z = np.load(f); names = sorted(k for k in Z.files if not k.endswith('_x')); R = {s[0]: [] for s in SH}; I = {}
    for _ in range(40000):
        k = names[rng.integers(len(names))]; I.setdefault(k, Z[k].astype(bool)); a = I[k]
        if min(a.shape) <= HW: continue
        y, x = rng.integers(a.shape[0] - HW), rng.integers(a.shape[1] - HW); m = a[y:y + HW, x:x + HW]; s = m.mean()
        for c, lo, hi in SH:
            if lo <= s < hi and len(R[c]) < n: R[c].append(m.copy())
        if all(len(v) == n for v in R.values()): break
    return R
def main():
    p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'weights', 'seal', 'allow', 'out')]; p.add_argument('--device', required=True, choices=['cpu', 'mps']); p.add_argument('--go'); p.add_argument('--dry', action='store_true'); a = p.parse_args(); a.device != 'mps' or a.go and os.path.exists(a.go) or stop('no gpuq grant'); os.path.exists(a.out) and stop('output exists'); Z = json.load(open(a.seal)); SP = json.load(open(a.split)); A.md5f(a.split) == Z['split'] or stop('other split'); NW = [n for n in Z['weights'] if '__1B__' in n]; NW = NW[:1] if a.dry else NW
    import torch; torch.set_num_threads(4); cv2.setNumThreads(1); cg, px, a2, run = A.frozen(); T3.stem3.add(px, a2); T3.stem3.full_precision(); PK = {f: cg5.Pack(a.pack, f, 'train') for f in (0, 1)}; own = set(SP['cells']['1B']['train']); comp = {q['win']: q['comp'] for q in json.load(open(f'{a.pack}/MANIFEST_V5.json'))['windows']}
    W = [(f, w) for f, P in PK.items() for w in range(len(P.names)) if P.w[w]['sample'] == 'PHerc0814' and P.names[w] in SP['cells']['1A']['train']]; any(PK[f].names[w] in own for f, w in W) and stop("a window of 1B's training"); rng = np.random.default_rng(9301); W = [W[i] for i in rng.permutation(len(W))]; W = [q for q in W if np.asarray(PK[q[0]].pap[q[1]]).astype(bool)[224:800, 224:800].mean() > .6][:2 if a.dry else 24]; S = shapes(a.allow, np.random.default_rng(9501), len(W)); disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (33, 33)).astype(bool); R = {}; G = [comp[PK[f].names[w]] for f, w in W]; print(len(W), 'windows on', len(set(G)), 'places,', len(NW), 'readers; blank shapes', {k: len(v) for k, v in S.items()}, flush=True)
    for j, n in enumerate(NW):
        A.md5f(f'{a.weights}/{n}.pt') == Z['weights'][n] or stop(f'{n} is not the sealed weight'); m = px.build_net(a2.NETS[T3.NET]); m.load_state_dict(torch.load(f'{a.weights}/{n}.pt', map_location='cpu')); m = m.to(a.device).eval()
        def go(v, st):
            with torch.no_grad(): return torch.sigmoid(m(torch.from_numpy(((v.astype(np.float32) - st[0]) / st[1])[None]).to(a.device)))[0].float().cpu().numpy()
        def numbers(v, k):
            """region's own centre, scale and the reader's numbers, over known px k"""
            st = (float(v[:, k].mean()), float(v[:, k].std())); return st, tiled_numbers(m, go, v, k, st)
        def scored(v, q): return tiled_scores(m, go, v, q)
        def put(line, o, b, ok, i, r2):
            if ok.sum() < 4000: return
            rk = lambda z: (lambda y: np.searchsorted(np.sort(y[ok]), y) / ok.sum())(px.smooth(z)); x, y = rk(b), rk(o)
            for cy, cx in E.disks(ok, r2): s = (slice(cy - 16, cy + 17), slice(cx - 16, cx + 17)); R.setdefault(line, []).append((i, j, float((y[s] - x[s])[disc].mean())))
        full = {}
        for i, (f, w) in enumerate(W):
            V = np.array(PK[f].sv[w]); P = np.asarray(PK[f].pap[w]).astype(bool); r2 = np.random.default_rng([9502, i]); q0 = numbers(V, P); full[i] = q0; ref = scored(V, q0); e = np.zeros((HW, HW), bool); e[64:-64, 64:-64] = 1
            for s in (slice(0, 512), slice(512, 1024)): b = np.zeros_like(P); b[:, s] = 1; k = P & b; h = np.zeros_like(P); h[64:-64, s.start + 64:s.stop - 64] = 1; k.sum() > 40000 and put('HALF', scored(V, numbers(V[:, :, s], P[:, s])), ref, P & h, i, r2)
            a_, b_ = (slice(0, 768),) * 2, (slice(256, 1024),) * 2; h = np.zeros_like(P); h[320:704, 320:704] = 1; min(P[a_].sum(), P[b_].sum()) > 40000 and put('CORNER', scored(V, numbers(V[(slice(None),) + a_], P[a_])), scored(V, numbers(V[(slice(None),) + b_], P[b_])), P & h, i, r2)
            for c, *_ in SH:
                if i >= len(S[c]): continue
                K = S[c][i]; k = K & P
                if k.sum() < 20000: continue
                d = ndi.distance_transform_edt(K); v = V.astype(np.float32).copy(); v[:, ~K] = V[:, k].mean(1)[:, None]; put(f'BLANK {c}', scored(v, numbers(v, k)), ref, k & e & (d >= 64), i, r2)
        for i, (f, w) in enumerate(W):
            g = [x for x in range(len(W)) if G[x] == G[i]]
            if len(g) < 2: continue
            V = np.array(PK[f].sv[w]); P = np.asarray(PK[f].pap[w]).astype(bool); q = (tuple(float(z) for z in np.mean([full[x][0] for x in g], 0)), [tuple(sum(full[x][1][t][u] for x in g) / len(g) for u in (0, 1)) for t in range(len(full[i][1]))]); e = np.zeros((HW, HW), bool); e[64:-64, 64:-64] = 1; put('PLACE', scored(V, q), scored(V, full[i]), P & e, i, np.random.default_rng([9503, i]))
        print('read', n, flush=True)
    J = {}
    for l in ('HALF', 'CORNER', 'BLANK light', 'BLANK middle', 'BLANK heavy', 'PLACE'):
        if l not in R: print(l, 'no window'); continue
        q = R[l]; x = np.array([z[2] for z in q]); g = np.array([z[0] for z in q]); u = np.unique(g); rms = float(np.sqrt((x ** 2).mean())); B = [np.sqrt(np.concatenate([x[g == y] for y in np.random.default_rng([9504, b]).choice(u, len(u))]).__pow__(2).mean()) for b in range(400)]; dec = l != 'PLACE' and (not l.startswith('BLANK') or len(u) >= 10); J[l] = dict(disks=len(x), windows=len(u), rms=rms, rms95=np.percentile(B, [2.5, 97.5]).tolist(), mean=float(x.mean()), q95=float(np.quantile(abs(x), .95)), fine=bool(rms <= .02 and abs(x.mean()) <= .005), decides=dec); z = J[l]; print(f"{l:13s} {len(x):5d} disks, {len(u):2d} windows: rms {rms:.4f} [{z['rms95'][0]:.4f}, {z['rms95'][1]:.4f}], mean {z['mean']:+.4f}, 95 % under {z['q95']:.3f}  {('FINE' if z['fine'] else 'NOT FINE') if dec else '(report-only)'}")
    json.dump(dict(lines=J, dry=a.dry, code=A.md5f(os.path.abspath(__file__)), edges=A.md5f(os.path.abspath(E.__file__)), seal=A.md5f(a.seal)), open(a.out, 'w'), indent=1)
if __name__ == '__main__': main()

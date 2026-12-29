"""EDGES AND REGION FOR THE REPAIRED READERS (PLAN_REPAIR.md, the test rules: LABEL-FREE, no truth, letter or ink score is read or printed. Twin of edges3d.py 19344eaa and region3d.py a8a04f18: the same up to 24 windows of 0814 (1A's training half), seeds, shapes of 0211's protected areas, disks of radius 16 px, rank scale and bar (FINE = rms <= .02 and |mean| <= .005).
INPUT SCALE: the repaired reader no longer evens out its input, so the input takes the TRAINING's own scaling, median and IQR of the papyrus (px.norm_stats), not mean and spread as edges3d.py did.
A. ONE SCALE FOR ALL TILES (how a map would be made; DECIDES): MOVED, WHOLE 1024, SMALL 320, BLANK c / z (blanks filled with the scale's centre / with 0) light, middle, heavy; far = 64 px or more from a blank, near = 24 to 64 px
B. EACH REGION ITS OWN SCALE (as REGION.txt; says whether regions may scale themselves): HALF, CORNER, BLANK own (median and IQR of the known px only), PLACE
C. UNKNOWN SURROUNDINGS, report-only: spots on known papyrus by the share of unknown px within 48 px (fill c): under 25 %, 25 to 50 %, over 50 %
"""
import argparse, json, os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import cv2, numpy as np, train3b as B, edges3d as E; from scipy import ndimage as ndi; A, cg5, stop, T, O0, HW = E.A, E.cg5, E.stop, E.T, E.O0, 1024
def scale(v, k):
    """px.norm_stats' rule on given px"""
    x = np.asarray(v)[:, ::8, ::8][:, k[::8, ::8]]; a, m, b = np.percentile(x, [25, 50, 75]); return float(m), float(max(b - a, 1))
def main():
    p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'weights', 'seal', 'allow', 'out')]; p.add_argument('--device', required=True, choices=['cpu', 'mps']); p.add_argument('--go'); p.add_argument('--dry', action='store_true'); a = p.parse_args(); a.device != 'mps' or a.go and os.path.exists(a.go) or stop('no gpuq grant'); os.path.exists(a.out) and stop('output exists'); Z = json.load(open(a.seal)); SP = json.load(open(a.split)); A.md5f(a.split) == Z['split'] and Z['net'] == 'HB' or stop('other split or net'); Z['dry'] and not a.dry and stop('a dry seal'); NW = list(Z['weights'])[:1] if a.dry else list(Z['weights'])
    import torch; torch.set_num_threads(4); cv2.setNumThreads(1); cg, px, a2, run = A.frozen(); B.add(px, a2); B.stem3.full_precision(); PK = {f: cg5.Pack(a.pack, f, 'train') for f in (0, 1)}; own = set(SP['cells']['1B']['train']); comp = {q['win']: q['comp'] for q in json.load(open(f'{a.pack}/MANIFEST_V5.json'))['windows']}; W = [(f, w) for f, P in PK.items() for w in range(len(P.names)) if P.w[w]['sample'] == 'PHerc0814' and P.names[w] in SP['cells']['1A']['train']]; any(PK[f].names[w] in own for f, w in W) and stop("a window of 1B's training")
    rng = np.random.default_rng(9301); W = [W[i] for i in rng.permutation(len(W))]; W = [q for q in W if np.asarray(PK[q[0]].pap[q[1]]).astype(bool)[O0:O0 + T, O0:O0 + T].mean() > .6][:2 if a.dry else 24]; len(W) >= (2 if a.dry else 18) or stop('too few windows'); S = E.shapes(a.allow, rng, len(W)); disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (33, 33)).astype(bool); G = [comp[PK[f].names[w]] for f, w in W]; R = {}; print(len(W), 'windows on', len(set(G)), 'places,', len(NW), 'repaired readers', Z['arms'], flush=True)
    for j, n in enumerate(NW):
        A.md5f(f'{a.weights}/{n}.pt') == Z['weights'][n] or stop(f'{n} is not the sealed weight'); m = px.build_net(a2.NETS['HB']); m.load_state_dict(torch.load(f'{a.weights}/{n}.pt', map_location='cpu')); m = m.to(a.device).eval(); full = {}
        def go(v, st):
            with torch.no_grad(): return torch.sigmoid(m(torch.from_numpy(((np.asarray(v, np.float32) - st[0]) / st[1])[None]).to(a.device)))[0].float().cpu().numpy()
        def big(v, st):
            """a 1024 window in 576 tiles, 64 px of context at each cut, as px.infer"""
            o = np.empty((HW, HW), np.float32)
            for y0, ya, yb in ((0, 0, 512), (448, 512, 1024)):
                for x0, xa, xb in ((0, 0, 512), (448, 512, 1024)): o[ya:yb, xa:xb] = go(v[:, y0:y0 + 576, x0:x0 + 576], st)[ya - y0:yb - y0, xa - x0:xb - x0]
            return o
        def put(l, t, o, base, sc, z, i, r2):
            """sc: the px that carry the rank scale; z: where the disks lie"""
            if sc.sum() < 4000: return
            rk = lambda q: (lambda s: np.searchsorted(np.sort(s[sc]), s) / sc.sum())(px.smooth(q)); x, y = rk(base), rk(o)
            for cy, cx in E.disks(z, r2): q = (slice(cy - 16, cy + 17), slice(cx - 16, cx + 17)); R.setdefault((l, t), []).append((i, float((y[q] - x[q])[disc].mean())))
        for i, (f, w) in enumerate(W):
            V = np.array(PK[f].sv[w]); P = np.asarray(PK[f].pap[w]).astype(bool); s = (slice(O0, O0 + T),) * 2; v, P0 = V[(slice(None),) + s], P[s]; st = scale(V, P); full[i] = st; ref = go(v, st); r2 = np.random.default_rng([9302, i]); e = np.zeros((T, T), bool); e[64:-64, 64:-64] = 1
            b = np.zeros((T, T), np.float32); b[O0:, O0:] = go(V[:, 2 * O0:2 * O0 + T, 2 * O0:2 * O0 + T], st)[:T - O0, :T - O0]; k = P0 & e; k[:O0 + 64] = 0; k[:, :O0 + 64] = 0; put('A MOVED', 'far', b, ref, k, k, i, r2); k = P0 & e; W1 = big(V, st); put('A WHOLE 1024', 'far', W1[s], ref, k, k, i, r2); b[:] = 0; b[128:448, 128:448] = go(v[:, 128:448, 128:448], st); k = P0.copy(); k[:192] = 0; k[384:] = 0; k[:, :192] = 0; k[:, 384:] = 0; put('A SMALL 320', 'far', b, ref, k, k, i, r2)
            for cl, *_ in E.SH:
                K = S[cl][i]; kp = K & P0
                if kp.sum() < 4000: continue
                d = ndi.distance_transform_edt(K); far, near = kp & e & (d >= 64), kp & e & (d >= 24) & (d < 64); sh = cv2.blur((~K).astype(np.float32), (97, 97))
                if far.sum() < 4000: continue
                for t, c in (('c', st[0]), ('z', 0.)):
                    q = v.astype(np.float32).copy(); q[:, ~K] = c; o = go(q, st); put(f'A BLANK {t} {cl}', 'far', o, ref, far, far, i, r2); put(f'A BLANK {t} {cl}', 'near', o, ref, far, near, i, r2)
                    if t == 'c': [put(f'C unknown {nm}', 'near', o, ref, far, kp & e & (sh > lo) & (sh <= hi), i, r2) for nm, lo, hi in (('under 25 %', 0, .25), ('25 to 50 %', .25, .5), ('over 50 %', .5, 1.))]
                q = v.astype(np.float32).copy(); s2 = scale(v, kp); q[:, ~K] = s2[0]; put(f'B BLANK own {cl}', 'far', go(q, s2), ref, far, far, i, r2)
            e = np.zeros((HW, HW), bool); e[64:-64, 64:-64] = 1
            for x in (slice(0, 512), slice(512, 1024)):
                h = np.zeros((HW, HW), bool); h[64:-64, x.start + 64:x.stop - 64] = 1
                if P[:, x].sum() > 40000: put('B HALF', 'far', big(V, scale(V[:, :, x], P[:, x])), W1, P & h, P & h, i, r2)
            a_, b_ = (slice(0, 768),) * 2, (slice(256, 1024),) * 2; h = np.zeros((HW, HW), bool); h[320:704, 320:704] = 1
            if min(P[a_].sum(), P[b_].sum()) > 40000: put('B CORNER', 'far', big(V, scale(V[(slice(None),) + a_], P[a_])), big(V, scale(V[(slice(None),) + b_], P[b_])), P & h, P & h, i, r2)
        for i, (f, w) in enumerate(W):
            g = [x for x in range(len(W)) if G[x] == G[i]]
            if len(g) > 1: V = np.array(PK[f].sv[w]); P = np.asarray(PK[f].pap[w]).astype(bool); e = np.zeros((HW, HW), bool); e[64:-64, 64:-64] = 1; put('B PLACE', 'far', big(V, tuple(float(z) for z in np.mean([full[x] for x in g], 0))), big(V, full[i]), P & e, P & e, i, np.random.default_rng([9503, i]))
        print('read', n, flush=True)
    J = {}
    for (l, t), q in sorted(R.items()):
        x = np.array([z[1] for z in q]); g = np.array([z[0] for z in q]); u = np.unique(g); rms = float(np.sqrt((x ** 2).mean())); bs = [np.sqrt((np.concatenate([x[g == y] for y in np.random.default_rng([9303, b]).choice(u, len(u))]) ** 2).mean()) for b in range(400)]; dec = l[0] == 'A' and t == 'far' and (a.dry or len(u) >= 10); z = J[f'{l} | {t}'] = dict(disks=len(x), windows=len(u), rms=rms, rms95=np.percentile(bs, [2.5, 97.5]).tolist(), mean=float(x.mean()), q95=float(np.quantile(abs(x), .95)), fine=bool(rms <= .02 and abs(x.mean()) <= .005), decides=dec); print(f"{l:22s} {t:4s} {len(x):5d} disks, {len(u):2d} windows: rms {rms:.4f} [{z['rms95'][0]:.4f}, {z['rms95'][1]:.4f}], mean {z['mean']:+.4f}, 95 % under {z['q95']:.3f}  {'FINE' if z['fine'] else 'NOT FINE'}{'' if dec else ' (beside)'}")
    print('DECIDES, one scale for all tiles, 64 px or more from a blank:', 'FINE' if all(z['fine'] for z in J.values() if z['decides']) else 'NOT FINE'); json.dump(dict(lines=J, dry=a.dry, code=A.md5f(os.path.abspath(__file__)), seal=A.md5f(a.seal)), open(a.out, 'w'), indent=1)
if __name__ == '__main__': main()

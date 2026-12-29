"""
A CENTRED MAP: blocks of 16 x 16 px; each block is read from its own 128 x 128 crop with the block in the middle, and only the middle 16 x 16 is kept. A block's score then depends on the 56 to 64 px around it and on nothing else.
LINES: A STEPS (DECIDES): the centred map on a grid moved by 8 px against the grid at 0, where both exist | A BLANK light, far (72 px or more from a blank; exact 0 expected by construction) | near 24 to 64 px, beside | B USUAL, report-only: the centred map against today's single pass over the 576 px tile.
"""
import argparse, json, os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import cv2, numpy as np, edges3d as E, label3b as LB; from scipy import ndimage as ndi; A, cg5, stop, T, O0 = E.A, E.cg5, E.stop, E.T, E.O0; C, K16 = 128, 16
def main():
    p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'weights', 'seal', 'allow', 'out')]; p.add_argument('--device', required=True, choices=['cpu', 'mps']); p.add_argument('--go'); p.add_argument('--n', type=int, default=12); p.add_argument('--dry', action='store_true'); a = p.parse_args(); a.device != 'mps' or a.go and os.path.exists(a.go) or stop('no gpuq grant'); os.path.exists(a.out) and stop('output exists'); Z = json.load(open(a.seal)); SP = json.load(open(a.split)); A.md5f(a.split) == Z['split'] and Z['arms'] == ['RP'] or stop('other split or arm'); NW = list(Z['weights'])[:1] if a.dry else list(Z['weights'])
    import torch; torch.set_num_threads(4); cv2.setNumThreads(1); cg, px, a2, run = A.frozen(); E.T3.stem3.add(px, a2); E.T3.stem3.full_precision(); PK = {f: cg5.Pack(a.pack, f, 'train') for f in (0, 1)}; own = set(SP['cells']['1B']['train']); comp = {q['win']: q['comp'] for q in json.load(open(f'{a.pack}/MANIFEST_V5.json'))['windows']}; W = [(f, w) for f, P in PK.items() for w in range(len(P.names)) if P.w[w]['sample'] == 'PHerc0814' and P.names[w] in SP['cells']['1A']['train']]; any(PK[f].names[w] in own for f, w in W) and stop("a window of 1B's training")
    rng = np.random.default_rng(9301); W = [W[i] for i in rng.permutation(len(W))]; W = [q for q in W if np.asarray(PK[q[0]].pap[q[1]]).astype(bool)[O0:O0 + T, O0:O0 + T].mean() > .6][:2 if a.dry else a.n]; S = E.shapes(a.allow, rng, len(W)); disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (33, 33)).astype(bool); G = [comp[PK[f].names[w]] for f, w in W]; R = {}; print(len(W), 'windows on', len(set(G)), 'places,', len(NW), "of today's sealed readers", flush=True)
    for j, n in enumerate(NW):
        A.md5f(f'{a.weights}/{n}.pt') == Z['weights'][n] or stop(f'{n} is not the sealed weight'); m = px.build_net(a2.NETS['HS']); m.load_state_dict(torch.load(f'{a.weights}/{n}.pt', map_location='cpu')); m = m.to(a.device).eval()
        def go(v, st):
            with torch.no_grad(): return torch.sigmoid(m(torch.from_numpy(((np.asarray(v, np.float32) - st[0]) / st[1])).to(a.device)))[:, 0] if False else None
        def net(X, st):
            o = []
            with torch.no_grad():
                for b in range(0, len(X), 32): o.append(torch.sigmoid(m(torch.from_numpy(((np.stack(X[b:b + 32]).astype(np.float32) - st[0]) / st[1])).to(a.device))).float().cpu().numpy().reshape(-1, C, C))
            return np.concatenate(o)
        def centred(v, st, off, cover):
            """centred map of v (17, T, T); blocks start at off + 16 k inside [64, T - 64); only blocks whose crop touches 'cover' (None = all) are read, the rest copied from 'base'"""
            o = np.full((T, T), np.nan, np.float32); B = [(y, x) for y in range(off, T - 64 - K16 + 1, K16) for x in range(off, T - 64 - K16 + 1, K16)]
            if cover is not None: B = [(y, x) for y, x in B if cover[y + 8 - 64:y + 8 + 64, x + 8 - 64:x + 8 + 64].any()]
            X = [v[:, y + 8 - 64:y + 8 + 64, x + 8 - 64:x + 8 + 64] for y, x in B]
            for (y, x), q in zip(B, net(X, st) if X else []): o[y:y + K16, x:x + K16] = q[56:72, 56:72]
            return o
        def put(l, t, o, base, sc, z, i, r2):
            ok = sc & ~np.isnan(o) & ~np.isnan(base)
            if ok.sum() < 4000: return
            rk = lambda q: (lambda s: np.searchsorted(np.sort(s[ok]), s) / ok.sum())(px.smooth(np.nan_to_num(q))); x, y = rk(base), rk(o)
            for cy, cx in E.disks(z & ok, r2): q = (slice(cy - 16, cy + 17), slice(cx - 16, cx + 17)); R.setdefault((l, t), []).append((i, float((y[q] - x[q])[disc].mean())))
        for i, (f, w) in enumerate(W):
            V = np.array(PK[f].sv[w]); P = np.asarray(PK[f].pap[w]).astype(bool); s = (slice(O0, O0 + T),) * 2; v, P0 = V[(slice(None),) + s], P[s]; st = LB.scale(V, P); r2 = np.random.default_rng([9302, i]); e = np.zeros((T, T), bool); e[80:-80, 80:-80] = 1
            c0 = centred(v, st, 64, None); c8 = centred(v, st, 72, None); put('A STEPS 8 px', 'far', c8, c0, P0 & e, P0 & e, i, r2)
            with torch.no_grad(): u = torch.sigmoid(m(torch.from_numpy(((v.astype(np.float32) - st[0]) / st[1])[None]).to(a.device)))[0].float().cpu().numpy().reshape(T, T)
            put('B USUAL (single pass)', 'beside', c0, u, P0 & e, P0 & e, i, r2)
            Kb = S['light'][i]
            if (Kb & P0).sum() > 4000:
                q = v.astype(np.float32).copy(); q[:, ~Kb] = st[0]; cb = c0.copy(); nb = centred(q, st, 64, ~Kb); cb[~np.isnan(nb)] = nb[~np.isnan(nb)]; d = ndi.distance_transform_edt(Kb)
                put('A BLANK light', 'far', cb, c0, P0 & e & Kb & (d >= 72), P0 & e & Kb & (d >= 72), i, r2); put('A BLANK light', 'near', cb, c0, P0 & e & Kb & (d >= 24) & (d < 64), P0 & e & Kb & (d >= 24) & (d < 64), i, r2)
        print('read', n, flush=True)
    J = {}
    for (l, t), q in sorted(R.items()):
        x = np.array([z[1] for z in q]); g = np.array([z[0] for z in q]); u = np.unique(g); rms = float(np.sqrt((x ** 2).mean())); bs = [np.sqrt((np.concatenate([x[g == y] for y in np.random.default_rng([9303, b]).choice(u, len(u))]) ** 2).mean()) for b in range(400)]; dec = l[0] == 'A' and t == 'far'; z = J[f'{l} | {t}'] = dict(disks=len(x), windows=len(u), rms=rms, rms95=np.percentile(bs, [2.5, 97.5]).tolist(), mean=float(x.mean()), q95=float(np.quantile(abs(x), .95)), fine=bool(rms <= .02 and abs(x.mean()) <= .005), decides=dec); print(f"{l:24s} {t:6s} {len(x):5d} disks, {len(u):2d} windows: rms {rms:.4f} [{z['rms95'][0]:.4f}, {z['rms95'][1]:.4f}], mean {z['mean']:+.4f}, 95 % under {z['q95']:.3f}  {'FINE' if z['fine'] else 'NOT FINE'}{'' if dec else ' (beside)'}")
    print(f"{'DRY, MEANS NOTHING. ' if a.dry else ''}DECIDES, centred crops:", 'FINE' if all(z['fine'] for z in J.values() if z['decides']) and J else 'NOT FINE'); json.dump(dict(lines=J, dry=a.dry, code=A.md5f(os.path.abspath(__file__)), seal=A.md5f(a.seal)), open(a.out, 'w'), indent=1)
if __name__ == '__main__': main()

# lab scale, 17 Dec: Test R of PREDICTIONS2.md (report-only; released, not blind).
# Pair THE SAME letter across the two renders of one papyrus (centroid -> scroll voxels through each render's own tifxyz mesh,
# mutual nearest neighbours <= 20 vox) and compare the per-piece strengths already in out/O211.npy (no render pixel is read).
#
#        python -I -B pair.py --selftest                                  (synthetic data only; reads no input)
import sys, json, hashlib, time
import numpy as np

NB = 2000; THR = 20.0; SENS = (10.0, 40.0); STEP = 20.0
MESH = {'PLACE_E': 'DATA/firstletters/data/winners/PHerc0211/segments/PLACE-PLACE_E-lines123-v9/mesh/PLACE-on-PLACE-9.362um.tifxyz',
        'PLACE_F': 'DATA/downloads/aranke_meshes_1202/clipped/PLACE_F-PLACE-manual-v1',
        'PLACE_D': 'DATA/downloads/aranke_meshes_1202/clipped/PLACE_Dm01st3-grown',
        'PLACE_Dm': 'DATA/downloads/aranke_meshes_1202/clipped/PLACE_Dm01st3-manual-v3'}
WANT_MESH = {'PLACE_E': ('8d1edb37', 'c5cfcdcd', 'a2a564a2'), 'PLACE_F': ('bdfd518f', '774a29ea', '0397e94f'), 'PLACE_D': ('4f51b208', 'cd92d421', '058df66c'), 'PLACE_Dm': ('aa4daa01', '0d7591d6', 'ef0dee79')}
PAIRS = (('papyrus 1', 'PLACE_E', 'PLACE_F'), ('papyrus 2', 'PLACE_Dm', 'PLACE_D'))   # (label, primary render, re-render)


def md5f(p): return hashlib.md5(open(p, 'rb').read()).hexdigest()


def load_mesh(name):
    import tifffile
    a = []
    for c, w in zip('xyz', WANT_MESH[name]):
        f = f'{MESH[name]}/{c}.tif'; assert md5f(f).startswith(w), f'REFUSED: {f}'; a.append(tifffile.imread(f).astype(np.float64))
    return np.stack(a, -1)


def to3d(G, r, c):
    """bilinear on the grid (every STEP render px) at render px (r, c); invalid corner nodes (any coord <= 0) are skipped
    (weights renormalised); if all four are invalid, the nearest valid node within 2 grid steps; else NaN"""
    ok = (G > 0).all(-1); gr, gc = r / STEP, c / STEP; i0, j0 = int(np.floor(gr)), int(np.floor(gc)); fr, fc = gr - i0, gc - j0
    acc, ws = np.zeros(3), 0.0
    for di, dj, w in ((0, 0, (1 - fr) * (1 - fc)), (1, 0, fr * (1 - fc)), (0, 1, (1 - fr) * fc), (1, 1, fr * fc)):
        i, j = i0 + di, j0 + dj
        if 0 <= i < G.shape[0] and 0 <= j < G.shape[1] and ok[i, j] and w > 0: acc += w * G[i, j]; ws += w
    if ws > 1e-9: return acc / ws
    best = None
    for i in range(max(0, i0 - 2), min(G.shape[0], i0 + 4)):
        for j in range(max(0, j0 - 2), min(G.shape[1], j0 + 4)):
            if ok[i, j]:
                d = (i - gr) ** 2 + (j - gc) ** 2
                if best is None or d < best[0]: best = (d, G[i, j])
    return best[1].copy() if best is not None else np.full(3, np.nan)


def mutual_nn(PA, PB, thr):
    """indices (ia, ib, dist) of mutual nearest neighbours with distance <= thr"""
    if len(PA) == 0 or len(PB) == 0: return []
    D = np.linalg.norm(PA[:, None, :] - PB[None, :, :], axis=-1); D[~np.isfinite(D)] = np.inf
    ab = D.argmin(1); ba = D.argmin(0)
    return [(i, int(ab[i]), float(D[i, ab[i]])) for i in range(len(PA)) if ba[ab[i]] == i and D[i, ab[i]] <= thr]


def boot_mean(vals, places, seed):
    vals = np.asarray(vals, float); u, inv = np.unique(np.asarray(places), return_inverse=True); G = [np.flatnonzero(inv == k) for k in range(len(u))]
    rr = np.random.default_rng(seed); bs = [vals[np.concatenate([G[j] for j in rr.integers(len(G), size=len(G))])].mean() for _ in range(NB)]
    lo, hi = np.percentile(bs, [2.5, 97.5]); return float(vals.mean()), float(lo), float(hi)


def piece_values(p, qu, v='M'):
    b = [h[f'bare_s_{v}'] for h in p['hosts'] if f'bare_s_{v}' in h and np.isfinite(h[f'bare_s_{v}'])]
    bp = [h[f'bare_{v}'] for h in p['hosts'] if f'bare_{v}' in h and np.all(np.isfinite(h[f'bare_{v}']))]
    rv = p.get(f'real_s_{v}', np.nan); rp = p.get(f'real_{v}')
    if not b or not np.isfinite(rv) or not bp or rp is None: return None
    d = np.asarray(rp) - np.mean(bp, 0)
    return dict(strength=float(rv - np.mean(b)), band08=float(qu[:9] @ d[:9]), band913=float(qu[9:14] @ d[9:14]))


def analyse(sets, thr_list, seed0=81):
    """sets: {label: (A list of (place, xyz, values), B list of (xyz, values))}"""
    out = {}
    for thr in thr_list:
        rows = []
        for lab, (A, B) in sets.items():
            PA = np.array([a[1] for a in A]) if A else np.zeros((0, 3)); PB = np.array([b[0] for b in B]) if B else np.zeros((0, 3))
            for ia, ib, dist in mutual_nn(PA, PB, thr): rows.append(dict(papyrus=lab, place=A[ia][0], ia=ia, ib=ib, dist=dist, **{f'D_{k}': B[ib][1][k] - A[ia][2][k] for k in ('strength', 'band08', 'band913')}))
        res = dict(n_pairs=len(rows), pairs=rows)
        if len(rows) >= 8:
            for k in ('strength', 'band08', 'band913'): res[f'D_{k}'] = boot_mean([r[f'D_{k}'] for r in rows], [r['place'] for r in rows], seed=seed0)
            for lab in sets:
                rr_ = [r for r in rows if r['papyrus'] == lab]
                if len(rr_) >= 4: res[f'D_strength {lab}'] = boot_mean([r['D_strength'] for r in rr_], [r['place'] for r in rr_], seed=seed0 + 1)
        out[thr] = res
    return out


def selftest():
    rr = np.random.default_rng(0)
    # plane mesh: x = 9 + 1.0 * col_px, y = 50 + 1.0 * row_px, z = 300 (grid every 20 px); one invalid node
    gr, gc = np.meshgrid(np.arange(60) * STEP, np.arange(80) * STEP, indexing='ij'); G = np.stack([9 + gc, 50 + gr, np.full_like(gr, 300.)], -1); G[10, 10] = -1
    p = to3d(G, 137.0, 455.0); assert np.allclose(p, [9 + 455, 50 + 137, 300]), p
    p = to3d(G, 200.0, 200.0); assert np.isfinite(p).all() and abs(p[0] - (9 + 200)) <= STEP * 1.5, p     # invalid node: neighbours used
    # second mesh = same surface, shifted render origin by (100, -60) px and 3 vox in z
    G2 = np.stack([9 + gc - 60, 50 + gr + 100, np.full_like(gr, 303.)], -1)
    truth = rr.uniform(200, 900, size=(15, 2)); A, B = [], []
    for k, (r, c) in enumerate(truth):
        vA = dict(strength=rr.normal(0, .3), band08=rr.normal(0, .1), band913=rr.normal(0, .1)); vB = {kk: vv + .2 for kk, vv in vA.items()}
        A.append((f'blk{k // 2}', to3d(G, r, c), vA)); B.append((to3d(G2, r - 100 + rr.normal(0, 2), c + 60 + rr.normal(0, 2)), vB))
    B.append((np.array([5000., 5000., 300.]), dict(strength=9., band08=9., band913=9.)))   # a decoy with no partner
    res = analyse({'syn': (A, B)}, (THR,))[THR]
    assert res['n_pairs'] == 15, res['n_pairs']; assert all(r['ia'] == r['ib'] for r in res['pairs']); assert abs(res['D_strength'][0] - .2) < 1e-9 and abs(res['D_band08'][0] - .2) < 1e-9
    # far apart -> no pairs
    res2 = analyse({'syn': (A, [(b[0] + np.array([0, 0, 50.]), b[1]) for b in B])}, (THR,))[THR]; assert res2['n_pairs'] == 0, res2['n_pairs']
    print('SELFTEST PASS: mapping, invalid-node fallback, mutual-NN pairing (15 of 15, decoy ignored, 50-vox offset -> 0 pairs), paired mean D = planted +0.2')


def main(o211f, pubf, outp):
    t0 = time.time(); R = np.load(o211f, allow_pickle=True).item()   # pickle: our own scale.py output in this folder (trusted), md5 recorded below
    q = np.load(pubf)['q'].astype(float); qu = q / np.linalg.norm(q)
    L = []; say = lambda *a: L.append(' '.join(str(x) for x in a)); sets = {}; info = {}
    for lab, a, b in PAIRS:
        GA, GB = load_mesh(a), load_mesh(b); SA, SB = [], []
        for p in R[a]['pieces']:
            v = piece_values(p, qu)
            if v: SA.append((f'{a}|{int(p["cy"]) // 512}|{int(p["cx"]) // 512}', to3d(GA, float(p['cy']), float(p['cx'])), v))
        for p in R[b]['pieces']:
            v = piece_values(p, qu)
            if v: SB.append((to3d(GB, float(p['cy']), float(p['cx'])), v))
        SA = [s for s in SA if np.isfinite(s[1]).all()]; SB = [s for s in SB if np.isfinite(s[0]).all()]
        sets[lab] = (SA, SB); info[lab] = dict(primary=a, rerender=b, pieces_primary=len(SA), pieces_rerender=len(SB))
    res = analyse(sets, (THR,) + SENS)
    say('== Test R (PREDICTIONS2.md): the SAME letter on both renders of one papyrus; D = re-render minus primary (report-only; released, not blind) ==')
    for lab in sets: say(f'  {lab}: {info[lab]["primary"]} {info[lab]["pieces_primary"]} pieces, {info[lab]["rerender"]} {info[lab]["pieces_rerender"]} pieces with 3D centroids')
    for thr in (THR,) + SENS:
        r = res[thr]; tag = 'VERDICT LINE' if thr == THR else 'sensitivity only'
        if r['n_pairs'] < 8: say(f'  <= {thr:.0f} vox ({tag}): {r["n_pairs"]} pairs -> too few, uninformative'); continue
        f3 = lambda v: f'{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]'
        per = ' | '.join(f'{lab} {f3(r[f"D_strength {lab}"])} ({sum(1 for x in r["pairs"] if x["papyrus"] == lab)})' for lab in sets if f'D_strength {lab}' in r)
        say(f'  <= {thr:.0f} vox ({tag}): {r["n_pairs"]} pairs (median distance {np.median([x["dist"] for x in r["pairs"]]):.1f} vox) | D strength {f3(r["D_strength"])} | D layers 0..8 {f3(r["D_band08"])} | D layers 9..13 {f3(r["D_band913"])}' + (f' | per papyrus: {per}' if per else ''))
    J = dict(made=time.strftime('%Y-%m-%d %H:%M:%S'), code_md5=md5f(__file__), inputs={'O211': (o211f, md5f(o211f)), 'PUB2 (q only)': (pubf, md5f(pubf)), 'meshes': {k: WANT_MESH[k] for k in MESH}}, info=info, results={str(k): v for k, v in res.items()}, secs=time.time() - t0)
    open(outp + '.txt', 'w').write('\n'.join(L) + '\n'); json.dump(J, open(outp + '.json', 'w'), indent=1, default=float); print('\n'.join(L))


if __name__ == '__main__':
    if sys.argv[1:2] == ['--selftest']: selftest()
    else: main(*sys.argv[1:4])

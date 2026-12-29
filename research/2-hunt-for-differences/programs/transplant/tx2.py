"""lab bench TRANSPLANT B (the test rules section 2: one word, BEYOND TEXTURE; terms of (121) section 2 that stand). PF0_TXB.md.
Letters: the EDIT-FREE study's fold-0 faint 0139 / 0814 letters (efree/out/EF_PROPS.npz e2f4ae18: read_mix's selection; exclusions asserted there).
D  = the letter's CT - Bl on R (R = the outline + 5 px; Bl = per layer normalised Gaussian (3 px) of the bare RING 6-20 px from the outline:
     papyrus, no ink label, >= 8 px from other labels), the estimator of the dry run (inputs/transplant_dry_1218).
D0 = the same estimator at the letter's first NEAR site (the same outline moved 8-64 px within the source window).
Host: a bare place in a fold-0 letter window of the same scroll, at another place (comp) than the source: the outline + 5 px on papyrus, no label and
     no teacher value >= 64 within 8 px (read_mix's 'bad' mask), < 1 % empty px; the first site of a seeded order (windows, then a 16 px grid).
Depth: one integer shift k = round(host surface - source surface), each the steepest change of the mean depth profile of bare px (source: its NEAR
     sites' outline px; host: its ring's bare px); D and D0 are moved by k (vacated layers 0), as the paint's mv.
Versions at the host (host + X on R; 8 bit, rounded and clipped): BARE (untouched), D, D0. Readers RP 1B s131-s134, mode W (yard_cause.score_W)
with the untouched window's statistics and blank reference from efree's prep cache (EFW__*), the stem map recomputed per window.
Words: BEYOND TEXTURE if D - D0 has its lower end above 0 (95 %, proof3d.est by the source letter's place, readers as seeds); D - BARE and
D0 - BARE printed beside. No other line. Commands: items OUT (no reader) | run OUT | lines OUT. CPU nice 17, 4 threads, <= 4 GB."""
import argparse, json, os, sys, time, hashlib
os.environ.setdefault('LE_DIALS', 'LABS/first_painters/data/teach/dials'); os.environ.setdefault('OMP_NUM_THREADS', '4')
HERE = os.path.dirname(os.path.abspath(__file__)); LB = os.path.dirname(HERE); sys.path.insert(0, f'{LB}/efree'); import efree as E, numpy as np, cv2
from scipy import ndimage as ndi
YC, cg5 = E.YC, E.cg5; EF = f'{LB}/efree/out'; PROPS_MD5 = 'e2f4ae182b7b6586a7fab3e7e3a6d973'; CHECKED = f'{HERE}/CHECKED_EXT2_TXB.txt'
RIN, RING, SIG, MINRING, VER = 5, (6, 20), 3., 200, ('BARE', 'D', 'D0')
def stop(x): print('REFUSED / STOP: ' + x, flush=True); sys.exit(1)
def filed():
    t = open(E.R122).read(); E.md5f(E.R122) == E.R122_MD5 and 'BEYOND TEXTURE' in t or stop('(105) 2c: no test rules naming this test')
def geom(p, k, H, m=28):
    """canvas around the outline k at p: (y0, x0), the outline on it, its distance map, R"""
    y0, x0 = max(0, p[0] - m), max(0, p[1] - m); y1, x1 = min(H, p[0] + k.shape[0] + m), min(H, p[1] + k.shape[1] + m); Kc = np.zeros((y1 - y0, x1 - x0), bool)
    Kc[p[0] - y0:p[0] - y0 + k.shape[0], p[1] - x0:p[1] - x0 + k.shape[1]] = k; d = cv2.distanceTransform((~Kc).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE); return (y0, x0), Kc, d, d <= RIN
def okring(P, w, own=None):
    t = P.t[w]; ink = t >= 64
    if own is not None: ink = ink & ~cv2.dilate(own.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    return (cv2.distanceTransform((~ink).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE) >= 8) & P.pap[w].astype(bool) & (t < 64)
def estimate(V, ok, p, k):
    """-> R's window rows and cols (in R's row-major order relative to p), the ring estimate (17, nR), the CT (17, nR), ring px, R px without an estimate, the ring's mean profile"""
    H = V.shape[1]; (y0, x0), Kc, d, R = geom(p, k, H); ring = (d >= RING[0]) & (d <= RING[1]) & ok[y0:y0 + Kc.shape[0], x0:x0 + Kc.shape[1]]
    Vc = np.asarray(V[:, y0:y0 + Kc.shape[0], x0:x0 + Kc.shape[1]], np.float64); B = np.full((Vc.shape[0], int(R.sum())), np.nan); need = np.ones(int(R.sum()), bool)
    for sg in (SIG, 2 * SIG, 4 * SIG, 8 * SIG):
        if not need.any(): break
        w = ndi.gaussian_filter(ring.astype(np.float64), sg, mode='constant', truncate=4.)[R]; use = need & (w >= 1e-3)
        if use.any(): B[:, use] = np.stack([ndi.gaussian_filter(v * ring, sg, mode='constant', truncate=4.)[R][use] for v in Vc]) / w[use]
        need &= ~use
    ii, jj = np.nonzero(R); return y0 + ii, x0 + jj, B, Vc[:, R], int(ring.sum()), int(need.sum()), (Vc[:, ring].mean(1) if ring.any() else None)
def mv(d, k):
    o = np.zeros_like(d); n = len(d)
    if k == 0: return d.copy()
    if abs(k) < n: o[max(k, 0):n + min(k, 0)] = d[max(-k, 0):n - max(k, 0)]
    return o
def items(a):
    filed(); E.pins(); px = E.A.frozen()[1]; E.md5f(f'{EF}/EF_PROPS.npz') == PROPS_MD5 or stop('other properties'); P = cg5.Pack(E.PACK, 0, 'train'); t0 = time.time()
    z, K = E.load_props(type('A', (), dict(out=EF))); n = len(K); wins = sorted(set(z['w'].tolist())); place = {w: str(z['place'][np.flatnonzero(z['w'] == w)[0]]) for w in wins}
    sc = {w: P.w[w]['sample'] for w in wins}; ok = {w: okring(P, w) for w in wins}
    bad = {w: cv2.dilate(((np.asarray(P.lab[w]) > 0) | (P.t[w] >= 64)).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))).astype(bool) | ~P.pap[w].astype(bool) for w in wins}
    vz = {w: (np.asarray(P.sv[w]) == 0).mean(0) for w in wins}; used = {w: [] for w in wins}; out, drop, ks = [], dict(letter_ring=0, near_ring=0, no_host=0, host_ring=0), []
    for q in range(n):
        w, p, k = int(z['w'][q]), tuple(int(v) for v in z['own'][q]), K[q]; p0 = tuple(int(v) for v in z['near'][q][0]); V = P.sv[w]; H = V.shape[1]
        i_, c_ = map(int, P.comps[int(z['j'][q]), :2]); own = (np.asarray(P.lab[w]) == c_) | (np.asarray(P.hal[w]) == c_)
        yy, xx, B, T, nr, lo, _ = estimate(V, okring(P, w, own), p, k)
        if nr < MINRING or lo: drop['letter_ring'] += 1; continue
        y0_, x0_, B0, T0, nr0, lo0, _ = estimate(V, ok[w], p0, k)
        if nr0 < MINRING or lo0: drop['near_ring'] += 1; continue
        (cy, cx), Kc, d, R = geom(p, k, H); rel = (yy - p[0], xx - p[1]); hit = None
        for hw in np.random.default_rng([8821, q]).permutation([x for x in wins if sc[x] == sc[w] and place[x] != place[w]]):
            g = [(y, x) for y in range(0, H - k.shape[0] - 10, 16) for x in range(0, H - k.shape[1] - 10, 16)]
            for gi in np.random.default_rng([8822, q, int(hw)]).permutation(len(g)):
                hy, hx = g[gi]; ry, rx = hy + rel[0], hx + rel[1]
                if ry.min() < 0 or rx.min() < 0 or ry.max() >= H or rx.max() >= H or bad[hw][ry, rx].any() or vz[hw][ry, rx].mean() >= .01: continue
                if any(abs(hy - u[0]) < 160 and abs(hx - u[1]) < 160 for u in used[hw]): continue
                Vh = P.sv[int(hw)]; _, _, Bh, Th, nrh, loh, prh = estimate(Vh, ok[int(hw)], (hy, hx), k)
                if nrh < MINRING or loh: continue
                hit = (int(hw), (hy, hx), prh); break
            if hit: break
        if hit is None: drop['no_host'] += 1; continue
        used[hit[0]].append(hit[1]); s_src = float(z['surf'][q]); s_h = E.surface(hit[2]); k_ = int(round(s_h - s_src)); ks.append(k_)
        out.append(dict(q=q, hw=hit[0], at=hit[1], k=k_, D=mv(T - B, k_).astype(np.float32), D0=mv(T0 - B0, k_).astype(np.float32), ry=hit[1][0] + rel[0], rx=hit[1][1] + rel[1], place=str(z['place'][q])))
    D = np.concatenate([o['D'] for o in out], 1); D0 = np.concatenate([o['D0'] for o in out], 1); kk = np.array(ks)
    print(f'TXB items: {len(out)} of {n} letters (dropped {drop}); host places differ from the source place for all; shift k (layers): median {np.median(kk):+.0f}, |k| <= 1 for {np.mean(np.abs(kk) <= 1):.0%}, range {kk.min()}..{kk.max()}', flush=True)
    rk = lambda X: float(np.sqrt((X ** 2).mean())); print(f'grey levels on R: D mean {D.mean():+.2f} rms {rk(D):.1f}; D0 mean {D0.mean():+.2f} rms {rk(D0):.1f} (D0 = the estimator\'s error on the hidden bare NEAR patch); {time.time() - t0:.0f} s', flush=True)
    off = np.concatenate([[0], np.cumsum([o['D'].shape[1] for o in out])]); f = f'{HERE}/out/TXB_ITEMS.npz'; os.makedirs(f'{HERE}/out', exist_ok=True)
    np.savez(f + '.tmp.npz', q=[o['q'] for o in out], hw=[o['hw'] for o in out], at=[o['at'] for o in out], k=kk, off=off, D=D, D0=D0, ry=np.concatenate([o['ry'] for o in out]), rx=np.concatenate([o['rx'] for o in out]),
             place=np.array([o['place'] for o in out]), meta=json.dumps(dict(code=E.md5f(os.path.abspath(__file__)), props=PROPS_MD5, drop=drop))); os.replace(f + '.tmp.npz', f); print(f'saved {f} md5 {E.md5f(f)}', flush=True)
def run(a):
    os.path.exists(CHECKED) or stop('no CHECKED_EXT2_TXB.txt'); filed(); px, a2, torch = E.frozen(); E.pins(); P = cg5.Pack(E.PACK, 0, 'train'); z = np.load(f'{HERE}/out/TXB_ITEMS.npz')
    json.loads(str(z['meta']))['code'] == E.md5f(os.path.abspath(__file__)) or stop('items of other code'); Zp, K = E.load_props(type('A', (), dict(out=EF))); nms, load = E.readers(px, a2, torch); n = len(z['q'])
    D_ = type('D', (), dict(V=staticmethod(lambda nm: P.sv[P.names.index(nm)]), P=staticmethod(lambda nm: P.pap[P.names.index(nm)])))
    for nm in nms:
        f = f'{HERE}/out/TXB__{nm}.npz'
        if os.path.exists(f): print('done already', nm, flush=True); continue
        m = load(nm); X = np.full((3, n), np.nan); CL = np.zeros((n, 3), int); t = time.time()
        for w in sorted(set(z['hw'].tolist())):
            st = px.norm_stats(D_, [P.names[w]], {})[0]; c = np.load(f'{EF}/cache/EFW__{nm}__{w}.npz'); np.allclose(c['st'], st) or stop('cache of another normalisation')
            S = [(torch.from_numpy(c['mu'][k]), torch.from_numpy(c['var'][k])) for k in (0, 1)]; V = np.asarray(P.sv[w]); G = E.FI.stem_map(m, E.FI.prep(V, st), S); sb = c['sb']
            for i in np.flatnonzero(z['hw'] == w):
                q = int(z['q'][i]); k = K[q]; at = tuple(int(v) for v in z['at'][i]); s = slice(z['off'][i], z['off'][i + 1]); ry, rx = z['ry'][s], z['rx'][s]
                Kt = np.zeros((160, 160), bool); h, w_ = min(160, k.shape[0]), min(160, k.shape[1]); Kt[:h, :w_] = k[:h, :w_]                # yard's score_W scores a 160 tile at 'at'
                for v, nmv in enumerate(VER):
                    if nmv == 'BARE': e = None
                    else: raw = V[:, ry, rx].astype(np.float64) + z[nmv][:, s]; CL[i, v] = int(((raw < -.5) | (raw > 255.5)).sum()); e = (ry, rx, np.clip(np.rint(raw), 0, 255).astype(np.uint8))
                    X[v, i] = YC.score_W(px, m, V, st, S, G, sb, Kt, at, e)
            del G
        np.savez(f + '.tmp.npz', X=X, clip=CL, meta=json.dumps(dict(reader=nm, code=E.md5f(os.path.abspath(__file__)), items=E.md5f(f'{HERE}/out/TXB_ITEMS.npz'), sec=time.time() - t, foot=YC.foot()))); os.replace(f + '.tmp.npz', f)
        print(f'SAVED {nm}: {n} letters, {time.time() - t:.0f} s (scores not printed)', flush=True)
def lines(a):
    os.path.exists(CHECKED) or stop('no CHECKED_EXT2_TXB.txt'); import proof3d as Q; z = np.load(f'{HERE}/out/TXB_ITEMS.npz'); Z = [np.load(f'{HERE}/out/TXB__T3__RP__1B__s{s}.npz') for s in (131, 132, 133, 134)]
    all(json.loads(str(x['meta']))['code'] == E.md5f(os.path.abspath(__file__)) for x in Z) or stop('other code'); pl = z['place']; P_ = sorted(set(pl)); g_ = np.searchsorted(P_, pl)
    def line(u, v):
        x = np.stack([Zr['X'][VER.index(u)] - Zr['X'][VER.index(v)] for Zr in Z]); kk = np.isfinite(x).all(0); n = np.zeros((len(P_), 1)); np.add.at(n, (g_[kk], 0), 1)
        d = np.stack([np.bincount(g_[kk], weights=r[kk], minlength=len(P_)) / np.maximum(n[:, 0], 1) for r in x]); return Q.est(n, {'1B': np.where(n[:, 0] > 0, d, np.nan)[:, :, None]})
    ln = lambda e: f'{e[0]:+.3f} [{e[0] - e[1]:+.3f}, {e[0] + e[1]:+.3f}] ({e[2]:.1f} effective places)'; B = line('D', 'D0')
    print(f'TRANSPLANT B: frozen 1B RP s131-s134, mode W; {len(z["q"])} fold-0 faint letters\' D and D0 added onto the same bare host (another place, same scroll), depth by one shift; places = the source letter\'s, resampled; readers as seeds; 95 %')
    print(f'  D - D0: {ln(B)} -> {"BEYOND TEXTURE" if B[0] - B[1] > 0 else "NOT SHOWN BEYOND TEXTURE"}'); print(f'  beside: D - BARE {ln(line("D", "BARE"))}; D0 - BARE {ln(line("D0", "BARE"))}')
    print(f'  disclosed: voxels clipped at 0/255, summed: D {int(Z[0]["clip"][:, 1].sum())}, D0 {int(Z[0]["clip"][:, 2].sum())}')
if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('cmd', choices=['items', 'run', 'lines']); p.add_argument('out', nargs='?'); a = p.parse_args(); dict(items=items, run=run, lines=lines)[a.cmd](a)

"""lab bench TEXTURE PLANTS (PF0_TPLANT.md; the judge's test rules to come). Fine surface detail (x - G1.2 x per layer, layers round(s)-3..+3 of the host
surface) damped or enhanced, x + (g - 1) w fine(x), at bare fold-0 hosts (tx2's host rule) under masks: LETTER (the outline K + 2 px), BLOB (an
ellipse with K + 2 px's second moments, scaled to LETTER's sum of w within 1 %), WHOLE (a tile of side max(160, box + 16) centred on the outline's
box), ROT (LETTER's w turned 90 degrees about its rounded centroid: exact); w = 1 on the core, falling linearly to 0 over 4 px outside it.
Doses g in DOSES. Printed twins: LOOK3 (look 3's fine_xy at .75: K + 8 px, look 3's inward 4 px feather, every layer) and its BLOB twin; BUMP x1,
x2.5 (REACH's SMOOTH ink at the paint's level, one seeded depth-law draw); MOVED / MOVED0 (tx2's D / D0, moved by one depth shift). BARE untouched.
Every version is rendered to uint8 against the host CT (rint, clip) and scored by yard_cause.score_W (mode W, the untouched window's statistics,
from a per-reader cache file made before the run). Score = mean over K of the rank of the smoothed map among the window's blank px.
Cell 0 (decides): RP 1B s131-s134 (RP_SEAL 45164a08). Cell 1 (beside): RP 1A s121-s124 (RP1A_SEAL 7be78976).
Commands: dry OUT (made-up input only: 1A training windows' bare sites, a made-up outline, reader s131) | items (no reader) | prep (TP_READERS)
          | run (TP_READERS) | recheck (s131 alone: BARE and LETTER .75 re-scored, must equal the saved scores) | lines
CPU: nice 17, <= 4 threads, <= 6 GB; no launch-time taskpolicy -b; no GPU."""
import argparse, json, os, sys, time
os.environ.setdefault('LE_DIALS', 'LABS/first_painters/data/teach/dials'); os.environ.setdefault('OMP_NUM_THREADS', '4')
HERE = os.path.dirname(os.path.abspath(__file__)); LB = os.path.dirname(HERE); sys.path[:0] = [f'{LB}/efree', f'{LB}/transplant']
import efree as E, tx2 as TX, numpy as np, cv2
YC, cg5, FI = E.YC, E.cg5, E.FI; EF = f'{LB}/efree/out'; OUT = f'{HERE}/out'; PROPS_MD5 = 'e2f4ae182b7b6586a7fab3e7e3a6d973'
PF0 = f'{HERE}/PF0_TPLANT.md'; RUL = os.environ.get('TP_FILED', 'LABS/checks/work/deliver_v8/preregs/the test rules'); RUL_MD5 = 'd3cc14708ca85692fc975121b7f75f97'   # the test rules
R129, R129_MD5 = os.path.join(os.path.dirname(RUL), 'the test rules'), 'd95aae00ce43ed952292454b831e8dbf'   # (129): E1 ratio form of TOO WEAK; E2 = C
PLAN_E2 = 'C'   # (129) E2 with the lead's yes (06:06): ROT kept, N = 200, 3 CPU processes (run_tplant.sh), <= 4 threads, <= 3 GB each; no shared writable cache
CHECKED = f'{HERE}/CHECKED_EXT2_TPLANT.txt'; SEAL1A, W1A, SEAL1A_MD5 = f'{E.TE}/RP1A_SEAL.json', f'{E.TE}/rp1a_set', '7be789765eaa50cbd43da83043eee2ae'
TX_MD5 = '9f583e7e'; DOSES = (.50, .75, .90, 1.10, 1.25, 1.50); MASKS = ('LETTER', 'BLOB', 'WHOLE', 'ROT'); SIGF, BAND, CORE, FEATH, LOOK3_MPX = 1.2, 3, 2, 4, 8
VER = ('BARE',) + tuple(f'{m}_{g:.2f}' for m in MASKS for g in DOSES) + ('LOOK3_0.75', 'LOOK3BLOB_0.75', 'BUMP_1', 'BUMP_2.5', 'MOVED', 'MOVED0')
CELLS = {0: [f'T3__RP__1B__s{s}' for s in (131, 132, 133, 134)], 1: [f'T3__RP__1A__s{s}' for s in (121, 122, 123, 124)]}
def stop(x): print('REFUSED / STOP: ' + x, flush=True); sys.exit(1)
class Placement(Exception): pass
STRICT = [True]
def bad_place(x):
    if STRICT[0]: stop(x)
    raise Placement(x)
def filed():
    os.path.exists(RUL) and E.md5f(RUL) == RUL_MD5 and 'TEXTURE PLANTS' in open(RUL).read() or stop('(105) 2c: no the test rulescc1470 naming this study')
    os.path.exists(R129) and E.md5f(R129) == R129_MD5 or stop('the test rulesaae00 (E1 / E2) is not in place')
def pins():
    E.pins(); E.md5f(TX.__file__).startswith(TX_MD5) or stop('tx2.py is not 9f583e7e'); E.md5f(f'{EF}/EF_PROPS.npz') == PROPS_MD5 or stop('other EDIT-FREE properties')
    E.md5f(SEAL1A) == SEAL1A_MD5 or stop('RP1A_SEAL is not 7be78976')
#
def readers(px, a2, torch, names):
    import json as J; Z = J.load(open(E.SEAL))['weights']; Z1 = J.load(open(SEAL1A))['weights']; DV = J.load(open(E.DEV))['weights']
    def load(n):
        (n in CELLS[0] or n in CELLS[1]) and n not in DV or stop(f'{n}: not one of the 8 real-ink readers')
        h, d = (Z[n], E.WTS) if n in CELLS[0] else (Z1[n], W1A); E.md5f(f'{d}/{n}.pt') == h or stop(f'{n} is not the sealed weight')
        m = px.build_net(a2.NETS[E.T3.NET]); m.load_state_dict(torch.load(f'{d}/{n}.pt', map_location='cpu', weights_only=True)); return m.eval()
    return [n for n in CELLS[0] + CELLS[1] if n in names], load
def assert_split(P, wins):
    SP = json.load(open(E.SPLIT)); tr = set(SP['cells']['1B']['train']) | set(SP['cells']['1A']['train']); sel = set(json.load(open(E.LIST_ea1))['windows'])
    v2 = {w['seg'] for w in json.load(open(E.V2S))['windows'] if w['part'] == 'TEST'}; rs = {s for L in json.load(open(E.RES))['reserved'].values() for s in L}; t0 = set(SP['cells']['0B']['test'])
    for w in wins: (P.names[w] in t0 and P.names[w] not in tr and P.names[w] not in sel and P.segs[w] not in v2 and P.segs[w] not in rs) or stop(f'host window {P.names[w]} is excluded')
# ---------------------------------------------------------------- masks and edits (pure numpy; shared by dry, items and run)
def canvas(p, k, H):
    """the canvas around the outline at p: window slices, K on it, and the WHOLE square (side max(160, box + 16), centred on the box)"""
    side = max(160, max(k.shape) + 16); cy, cx = p[0] + k.shape[0] // 2, p[1] + k.shape[1] // 2; m = side // 2 + 32
    y0, y1, x0, x1 = max(0, cy - m), min(H, cy + m), max(0, cx - m), min(H, cx + m); Kc = np.zeros((y1 - y0, x1 - x0), bool); Kc[p[0] - y0:p[0] - y0 + k.shape[0], p[1] - x0:p[1] - x0 + k.shape[1]] = k
    Wq = np.zeros_like(Kc); Wq[max(0, cy - side // 2 - y0):max(0, cy - side // 2 + side - y0), max(0, cx - side // 2 - x0):max(0, cx - side // 2 + side - x0)] = True; return (y0, y1, x0, x1), Kc, Wq
def dout(core): return cv2.distanceTransform((~core).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
def wout(core): return np.clip(1 - dout(core) / FEATH, 0, 1) * (dout(core) < FEATH)
def win(core): return np.clip(cv2.distanceTransform(core.astype(np.uint8), cv2.DIST_L2, 5) / 4, 0, 1)          # look 3's feather (ops3.feather)
def ellipse_like(core, wf):
    """an ellipse with core's second moments, centred on its centroid, scaled so that sum(wf(ellipse)) = sum(wf(core)) (bisection) -> (w, relative error)"""
    ys, xs = np.nonzero(core); c = np.array([ys.mean(), xs.mean()]); C = np.cov(np.stack([ys, xs]).astype(float)) + np.eye(2) * 1e-6; ev, U = np.linalg.eigh(C); target = wf(core).sum()
    yy, xx = np.mgrid[:core.shape[0], :core.shape[1]]; d = np.stack([yy - c[0], xx - c[1]], -1) @ U; r2 = (d[..., 0] ** 2 / (4 * ev[0]) + d[..., 1] ** 2 / (4 * ev[1]))
    lo, hi = .3, 3.
    for _ in range(60):
        s = (lo + hi) / 2; w = wf(r2 <= s * s)
        if w.sum() < target: lo = s
        else: hi = s
    best = min((wf(r2 <= t * t) for t in (lo, hi)), key=lambda w: abs(w.sum() - target)); return best, abs(best.sum() - target) / target
def rot90(w, c):
    """w turned 90 degrees about the integer point c (exact on the grid); px leaving the canvas are lost (counted)"""
    ys, xs = np.nonzero(w > 0); cy, cx = c; ny, nx = cy + (xs - cx), cx - (ys - cy)
    ok = (ny >= 0) & (ny < w.shape[0]) & (nx >= 0) & (nx < w.shape[1]); o = np.zeros_like(w); o[ny[ok], nx[ok]] = w[ys[ok], xs[ok]]; return o, int((~ok).sum())
def ell_area(K, n):
    """the test rules(a): the ellipse with K's second moments, centred on K's centroid, of area n px (closest count)"""
    ys, xs = np.nonzero(K); c = np.array([ys.mean(), xs.mean()]); C = np.cov(np.stack([ys, xs]).astype(float)) + np.eye(2) * 1e-6; ev, U = np.linalg.eigh(C)
    yy, xx = np.mgrid[:K.shape[0], :K.shape[1]]; d = np.stack([yy - c[0], xx - c[1]], -1) @ U; r2 = d[..., 0] ** 2 / (4 * ev[0]) + d[..., 1] ** 2 / (4 * ev[1]); lo, hi = .3, 3.
    for _ in range(60):
        t = (lo + hi) / 2
        if (r2 <= t * t).sum() < n: lo = t
        else: hi = t
    return min((r2 <= t * t for t in (lo, hi)), key=lambda e: abs(int(e.sum()) - n))
def centroid(M): ys, xs = np.nonzero(M); return np.array([ys.mean(), xs.mean()])
def plane_masks(Kc, Wq):
    """name -> (w, layer selector 'band' or 'all'); the scored regions (the test rules(a)): K, ROTR = rot90(K), BLOBR = the ellipse of K's moments and area |K|;
    the match errors; and (128)(c)'s placement asserts"""
    core = dout(Kc) <= CORE; wl = wout(core); wb, eb = ellipse_like(core, wout); c0 = tuple(int(v) for v in np.rint(centroid(Kc))); wr, lost = rot90(wl, c0); km = dout(Kc) <= LOOK3_MPX; w3 = win(km); w3b, e3 = ellipse_like(km, win)
    wq = np.clip(cv2.distanceTransform(np.pad(Wq, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1] / FEATH, 0, 1); rr, lr = rot90(Kc.astype(float), c0); ROTR = rr > 0; BLOBR = ell_area(Kc, int(Kc.sum()))
    ck = centroid(Kc); dr, db = float(np.abs(centroid(ROTR) - ck).max()), float(np.abs(centroid(BLOBR) - ck).max())
    A = dict(letter_core_has_K=bool(core[Kc].all()), rot_w_full_on_ROTR=bool(lr == 0 and (wr[ROTR] == 1).all()), rot_centroid=dr, blob_centroid=db, whole_full_on_K=bool((wq[Kc] == 1).all()))
    (A['letter_core_has_K'] and A['rot_w_full_on_ROTR'] and dr <= 1 and db <= 1 and A['whole_full_on_K'] and eb < .01 and e3 < .01) or bad_place(f'(128)(c) placement / match assert failed: {A}, blob err {eb:.4f}, look3blob err {e3:.4f}')
    return dict(LETTER=(wl, 'band'), BLOB=(wb, 'band'), WHOLE=(wq, 'band'), ROT=(wr, 'band'), LOOK3=(w3, 'all'), LOOK3BLOB=(w3b, 'all')), dict(K=Kc, ROTR=ROTR, BLOBR=BLOBR), \
        dict(blob=eb, look3blob=e3, rot_lost=lost, sw_letter=float(wl.sum()), sw_blob=float(wb.sum()), area_core=int(core.sum()), blobr_in_blob_core=float((wb[BLOBR] == 1).mean()), **A)
def fine(X): return X - np.stack([cv2.GaussianBlur(x, (0, 0), SIGF) for x in X])
def layers(s, sel): z = np.zeros(17); r = int(round(s)); z[max(0, r - BAND):min(17, r + BAND + 1)] = 1; return z if sel == 'band' else np.ones(17)
def render(Xc, D, sel_px):
    """-> rows, cols (canvas) and uint8 values of clip(rint(X + D)) on the px where D's plane mask is > 0; clipped voxel count"""
    ii, jj = np.nonzero(sel_px); raw = Xc[:, ii, jj] + D[:, ii, jj]; return ii, jj, np.clip(np.rint(raw), 0, 255).astype(np.uint8), int(((raw < -.5) | (raw > 255.5)).sum())
def bands_rms(dX, Kc, z):
    g1 = np.stack([cv2.GaussianBlur(x.astype(np.float32), (0, 0), E.S63) for x in dX]); g2 = np.stack([cv2.GaussianBlur(x.astype(np.float32), (0, 0), E.S25) for x in dX]); L = z > 0
    return [float(np.sqrt((b[L][:, Kc] ** 2).mean())) for b in (dX - g1, g1 - g2, g2)]
def versions(V, h, k, extra=None, power=False):
    """the 31 versions at host h (dict: at, s, bump, D, D0, ...): name -> e (window rows, cols, uint8 (17, n)) or None; with power: + per version
    (clipped voxels, FINE/MIDDLE/COARSE rms of the edit on K at the edit's layers before and after rendering)"""
    H = V.shape[1]; (y0, y1, x0, x1), Kc, Wq = canvas(h['at'], k, H); Xc = np.asarray(V[:, y0:y1, x0:x1], np.float32); Fc = fine(Xc); PM, RG, info = plane_masks(Kc, Wq); out, pw = {'BARE': None}, {}
    def add(name, D, z):
        sel = np.abs(D).max(0) > 0
        if not sel.any(): out[name] = None; pw[name] = (0, [0.] * 3, [0.] * 3, [0.] * 3); return
        ii, jj, val, cl = render(Xc, D, sel); out[name] = (y0 + ii, x0 + jj, val)
        if power: R = Xc.copy(); R[:, ii, jj] = val; pw[name] = (cl, bands_rms(D, Kc, z), bands_rms(R - Xc, Kc, z), bands_rms(R - Xc - D, Kc, z))
    for mk in MASKS:
        w, sel = PM[mk]; z = layers(h['s'], sel)
        for g in DOSES: add(f'{mk}_{g:.2f}', ((g - 1) * z[:, None, None] * w[None] * Fc).astype(np.float32), z)
    for mk in ('LOOK3', 'LOOK3BLOB'): w, sel = PM[mk]; z = layers(h['s'], sel); add(f'{mk}_0.75', (-.25 * z[:, None, None] * w[None] * Fc).astype(np.float32), z)
    if h.get('bump') is not None:
        bl = cv2.GaussianBlur(Kc.astype(np.float32), (0, 0), E.S25); bl = bl * (bl >= 1e-3 * bl.max()); B0 = bl[None] * h['bump'][:, None, None]
        for nm, f in (('BUMP_1', 1.), ('BUMP_2.5', 2.5)): add(nm, (f * B0).astype(np.float32), (h['bump'] > 0).astype(float))
    else: out['BUMP_1'] = out['BUMP_2.5'] = 'NA'
    for nm in ('MOVED', 'MOVED0'):
        if h.get(nm) is None: out[nm] = 'NA'; continue
        ry, rx = (h['ry'], h['rx']) if nm == 'MOVED' else (h['ry0'], h['rx0']); D = np.zeros_like(Xc); D[:, ry - y0, rx - x0] = h[nm]; add(nm, D, np.ones(17))
    assert set(out) == set(VER), sorted(set(VER) ^ set(out)); info['regions'] = {r: (y0 + np.nonzero(M)[0], x0 + np.nonzero(M)[1]) for r, M in RG.items()}; return out, pw, info
def identity_check(V, h, k):
    """g = 1 for every masked arm gives byte-identical CT (BARE); returns the max |difference| over all arms"""
    H = V.shape[1]; (y0, y1, x0, x1), Kc, Wq = canvas(h['at'], k, H); Xc = np.asarray(V[:, y0:y1, x0:x1], np.float32); Fc = fine(Xc); PM, _, _ = plane_masks(Kc, Wq); mx = 0.
    for mk, (w, sel) in PM.items():
        z = layers(h['s'], sel); D = (0. * z[:, None, None] * w[None] * Fc).astype(np.float32); sel_ = w > 0; ii, jj, val, _ = render(Xc, D, sel_); mx = max(mx, float(np.abs(val.astype(float) - Xc[:, ii, jj]).max()))
    return mx
# ---------------------------------------------------------------- hosts (tx2's rule, its seeds) and the per-host inputs; no reader
def kl_law():
    LW = json.load(open(f'{E.INK0A}/LAWS.json'))['depth']
    return {sc: np.bincount(np.array([int(np.floor(LW[f'1 {sc}']['c'] + r.uniform(-LW[f'1 {sc}']['a'], LW[f'1 {sc}']['a']) + r.random())) for r in [np.random.default_rng([8812, u]) for u in range(2000)]]) + 9, minlength=19) / 2000 for sc in ('PHerc0139', 'PHerc0814')}
def items(a):
    filed(); pins(); px = E.A.frozen()[1]; P = cg5.Pack(E.PACK, 0, 'train'); t0 = time.time(); z, K = E.load_props(type('A', (), dict(out=EF)))
    sub = np.load(f'{EF}/EF_GRAD__T3__RP__1B__s131.npz')['sub']; N = int(os.environ.get('TP_N', 200)); sub = sub[:N]; wins = sorted(set(z['w'].tolist())); assert_split(P, wins)
    place = {w: str(z['place'][np.flatnonzero(z['w'] == w)[0]]) for w in wins}; sc = {w: P.w[w]['sample'] for w in wins}; ok = {w: TX.okring(P, w) for w in wins}
    bad = {w: cv2.dilate(((np.asarray(P.lab[w]) > 0) | (P.t[w] >= 64)).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))).astype(bool) | ~P.pap[w].astype(bool) for w in wins}
    vz = {w: (np.asarray(P.sv[w]) == 0).mean(0) for w in wins}; used = {w: [] for w in wins}; H_, drop = [], dict(no_host=0, no_moved=0, no_moved0=0, no_bump=0, placement_skipped=0)
    import items3, diag_ct as Q1; q0 = Q1.lean(np.load(f'{os.environ["LE_DIALS"]}/unit.npy'))[0]; I = np.load(f'{E.INK0A}/ITEMS3_0A.npz')['items']; kl = kl_law()
    D_ = type('D', (), dict(V=staticmethod(lambda nm: P.sv[P.names.index(nm)]), P=staticmethod(lambda nm: P.pap[P.names.index(nm)])))
    for q in map(int, sub):
        w, p, k = int(z['w'][q]), tuple(int(v) for v in z['own'][q]), K[q]; p0 = tuple(int(v) for v in z['near'][q][0]); V = P.sv[w]; H = V.shape[1]
        (cy, cx), Kc, d, R = TX.geom(p, k, H); ii_, jj_ = np.nonzero(R); rel = (cy + ii_ - p[0], cx + jj_ - p[1]); hit = None
        for hw in np.random.default_rng([8821, q]).permutation([x for x in wins if sc[x] == sc[w] and place[x] != place[w]]):
            g = [(y, x) for y in range(0, H - k.shape[0] - 10, 16) for x in range(0, H - k.shape[1] - 10, 16)]
            for gi in np.random.default_rng([8822, q, int(hw)]).permutation(len(g)):
                hy, hx = g[gi]; ry, rx = hy + rel[0], hx + rel[1]
                if ry.min() < 0 or rx.min() < 0 or ry.max() >= H or rx.max() >= H or bad[hw][ry, rx].any() or vz[hw][ry, rx].mean() >= .01: continue
                if any(abs(hy - u[0]) < 160 and abs(hx - u[1]) < 160 for u in used[hw]): continue
                _, _, Bh, Th, nrh, loh, prh = TX.estimate(P.sv[int(hw)], ok[int(hw)], (hy, hx), k)
                if nrh < TX.MINRING or loh: continue
                STRICT[0] = False
                try: in_tile((int(hy), int(hx)), k, H)
                except Placement: drop['placement_skipped'] += 1; continue
                finally: STRICT[0] = True
                hit = (int(hw), (int(hy), int(hx)), prh); break
            if hit: break
        if hit is None: drop['no_host'] += 1; continue
        used[hit[0]].append(hit[1]); s_h = E.surface(hit[2]); kk = int(round(s_h - float(z['surf'][q]))); h = dict(q=q, hw=hit[0], at=hit[1], s=s_h, k=kk, ry=hit[1][0] + rel[0], rx=hit[1][1] + rel[1], place=str(z['place'][q]), hplace=place[hit[0]], scroll=sc[w])
        c_ = int(P.comps[int(z['j'][q]), 1]); own = (np.asarray(P.lab[w]) == c_) | (np.asarray(P.hal[w]) == c_)
        yy1, xx1, B, T, nr, lo, _ = TX.estimate(V, TX.okring(P, w, own), p, k); (yy1 - p[0] == rel[0]).all() and (xx1 - p[1] == rel[1]).all() or stop('the letter\'s R differs from its geometry'); h['MOVED'] = TX.mv(T - B, kk).astype(np.float32) if (nr >= TX.MINRING and not lo) else None
        yy0, xx0, B0, T0, nr0, lo0, _ = TX.estimate(V, ok[w], p0, k); h['MOVED0'] = TX.mv(T0 - B0, kk).astype(np.float32) if (nr0 >= TX.MINRING and not lo0) else None
        ry0, rx0 = hit[1][0] + yy0 - p0[0], hit[1][1] + xx0 - p0[1]; okk = (ry0 >= 0) & (ry0 < H) & (rx0 >= 0) & (rx0 < H); h['ry0'], h['rx0'] = ry0[okk], rx0[okk]       # D0's own R (it may be clipped differently)
        if h['MOVED0'] is not None: h['MOVED0'] = h['MOVED0'][:, okk]
        drop['no_moved'] += h['MOVED'] is None; drop['no_moved0'] += h['MOVED0'] is None
        r = I[int(z['item'][q])]; Kt, Mt = items3.masks(P, r); int(r[3]) == w or stop('paint item in another window'); sth = px.norm_stats(D_, [P.names[hit[0]]], {})[0]
        e = E.paint_of((q0, Mt), int(z['item'][q]), sth[1], h['scroll'], Kt); pr = np.clip(e[:, Kt].mean(1), 0, None)
        if pr.sum() > 0:
            prof = pr / pr.sum(); (cy0, cy1, cx0, cx1), Kc2, _ = canvas(h['at'], k, H); bl = cv2.GaussianBlur(Kc2.astype(np.float32), (0, 0), E.S25); lvl = float((q0 @ (bl[None] * prof[:, None, None])[:, Kc2]).mean() / sth[1])
            t = json.load(open(f'{E.TE}/dials/V2.json'))['S'][h['scroll']]['t']; dk = int(np.random.default_rng([8841, q]).choice(19, p=kl[h['scroll']])) - 9; h['bump'] = E.mv(prof * np.clip(t / max(lvl, 1e-2), 0, 12), dk); h['bump_k'] = dk
        else: h['bump'] = None; drop['no_bump'] += 1
        H_.append(h)
    print(f'TPLANT hosts: {len(H_)} of {len(sub)} outlines (dropped / missing {drop}); shift k median {np.median([h["k"] for h in H_]):+.0f}; {time.time() - t0:.0f} s', flush=True)
    # reader-free checks and the power table on every host
    PW = {v: [] for v in VER}; INF = []; idm = 0.
    for h in H_:
        V = P.sv[h['hw']]; k = K[h['q']]; idm = max(idm, identity_check(V, h, k)); _, pw, info = versions(V, h, k, power=True); info.pop('regions'); INF.append(info)
        for v in VER: PW[v].append(pw.get(v, (0, [np.nan] * 3, [np.nan] * 3, [np.nan] * 3)))
    eb = max(i['blob'] for i in INF); e3 = max(i['look3blob'] for i in INF); lost = sum(i['rot_lost'] for i in INF)
    print(f'checks: g = 1 vs BARE max |diff| {idm:.1f} (must be 0); BLOB sum-w error max {eb:.4f}, LOOK3BLOB {e3:.4f} (must be < .01); ROT px lost off the canvas {lost}', flush=True)
    (idm == 0 and eb < .01 and e3 < .01) or stop('an item check failed')
    print('power (mean over hosts): version: clipped voxels; rms of the edit on K at its layers FINE/MIDDLE/COARSE before -> after rendering; FINE rounding error; TOO WEAK if FINE signal / rounding < 2 ((129) E1)')
    for v in VER[1:]:
        x = PW[v]; cl = sum(u[0] for u in x); b = np.nanmean([u[1] for u in x], 0); a_ = np.nanmean([u[2] for u in x], 0); rn = np.nanmean([u[3] for u in x], 0)
        print(f'  {v:15s} clip {cl:6d}; {b[0]:5.2f}/{b[1]:5.2f}/{b[2]:5.2f} -> {a_[0]:5.2f}/{a_[1]:5.2f}/{a_[2]:5.2f}; rounding error FINE {rn[0]:.2f}, FINE signal/rounding {b[0] / max(rn[0], 1e-9):.1f}' + ('  TOO WEAK TO SAY' if b[0] / max(rn[0], 1e-9) < 2 and not v.startswith(('BUMP', 'MOVED')) else ''), flush=True)
    os.makedirs(OUT, exist_ok=True); f = f'{OUT}/TP_ITEMS.npz'; obj = lambda key: (lambda o: [o.__setitem__(i, h.get(key)) for i, h in enumerate(H_)] and o)(np.empty(len(H_), dtype=object))
    np.savez(f + '.tmp.npz', q=[h['q'] for h in H_], hw=[h['hw'] for h in H_], at=[h['at'] for h in H_], s=[h['s'] for h in H_], k=[h['k'] for h in H_], place=np.array([h['place'] for h in H_]), hplace=np.array([h['hplace'] for h in H_]), scroll=np.array([h['scroll'] for h in H_]),
             ry=obj('ry'), rx=obj('rx'), ry0=obj('ry0'), rx0=obj('rx0'), MOVED=obj('MOVED'), MOVED0=obj('MOVED0'), bump=obj('bump'), info=json.dumps(INF, default=float), power=json.dumps({v: [[u[0], list(u[1]), list(u[2]), list(u[3])] for u in PW[v]] for v in VER}, default=float),
             meta=json.dumps(dict(code=E.md5f(os.path.abspath(__file__)), props=PROPS_MD5, filed=RUL_MD5, r129=R129_MD5, plan=PLAN_E2, drop=drop, versions=VER)), allow_pickle=True)
    os.replace(f + '.tmp.npz', f); print(f'saved {f} md5 {E.md5f(f)} (no reader); peak {YC.foot()}', flush=True)
def load_items():
    z = np.load(f'{OUT}/TP_ITEMS.npz', allow_pickle=True); json.loads(str(z['meta']))['code'] == E.md5f(os.path.abspath(__file__)) or stop('items of other code'); n = len(z['q'])
    H_ = [dict(q=int(z['q'][i]), hw=int(z['hw'][i]), hplace=str(z['hplace'][i]), at=tuple(int(v) for v in z['at'][i]), s=float(z['s'][i]), ry=z['ry'][i], rx=z['rx'][i], ry0=z['ry0'][i], rx0=z['rx0'][i], MOVED=z['MOVED'][i], MOVED0=z['MOVED0'][i], bump=z['bump'][i]) for i in range(n)]; return z, H_
# ---------------------------------------------------------------- statistics cache (per reader and window; made before the run; never written by run)
def cache_file(nm, w): return f'{EF}/cache/EFW__{nm}__{w}.npz' if nm in CELLS[0] else f'{OUT}/cache/EFW__{nm}__{w}.npz'
def prep(a):
    filed(); pins(); px, a2, torch = E.frozen(); P = cg5.Pack(E.PACK, 0, 'train'); z, H_ = load_items(); rd = [n for n in CELLS[1] if n.split('__')[-1][1:] in os.environ['TP_READERS'].split(',')]
    nms, load = readers(px, a2, torch, rd); os.makedirs(f'{OUT}/cache', exist_ok=True); D_ = type('D', (), dict(V=staticmethod(lambda nm: P.sv[P.names.index(nm)]), P=staticmethod(lambda nm: P.pap[P.names.index(nm)]))); t = time.time()
    for nm in nms:
        m = load(nm)
        for w in sorted(set(int(x) for x in z['hw'])):
            f = cache_file(nm, w)
            if os.path.exists(f): continue
            st = px.norm_stats(D_, [P.names[w]], {})[0]; V, S, G, mp, sb = E.wpass(px, m, P, w, st, torch); del G, mp
            np.savez(f + '.tmp.npz', mu=np.stack([x[0].numpy() for x in S]), var=np.stack([x[1].numpy() for x in S]), sb=sb, st=np.array(st)); os.replace(f + '.tmp.npz', f)
        print(f'prep {nm}: {time.time() - t:.0f} s; peak {YC.foot()}', flush=True)
REG = ('K', 'ROTR', 'BLOBR')
def in_tile(at0, k, H):
    """placement for a host candidate: (128)(c)'s asserts (plane_masks) and every scored region within the scoring tile + 32 px; Placement if not"""
    (y0, y1, x0, x1), Kc, Wq = canvas(at0, k, H); _, RG, _ = plane_masks(Kc, Wq); at = tile_at(dict(at=at0), k, H)
    for r, M in RG.items():
        ys, xs = np.nonzero(M); ys, xs = ys + y0, xs + x0
        if not (ys.min() >= max(0, at[0] - 32) and ys.max() < min(H, at[0] + 192) and xs.min() >= max(0, at[1] - 32) and xs.max() < min(H, at[1] + 192)): bad_place(f'region {r} leaves the scoring tile')
def tile_at(h, k, H):
    """the scoring tile's corner: a 160 px tile centred on K's centroid (window-clipped); every region must lie within it + 32 px"""
    c = np.rint(np.argwhere(k).mean(0)).astype(int) + np.array(h['at']); return tuple(int(v) for v in np.clip(c - 80, 0, H - 160))
def score_regions(px, m, V, st, S, G, sb, at, e, regions):
    """one mode-W map of the version (yard_cause.map_W, its box around the tile at 'at'); per region: mean of the rank of the smoothed map among the blank px"""
    p, s = YC.map_W(m, V, st, S, G, at, e); sm = px.smooth(p); by0, by1, bx0, bx1, _ = YC.box(at); out = []
    for r in REG:
        ys, xs = regions[r]; (ys.min() >= max(by0, at[0] - 32) and ys.max() < min(by1, at[0] + 192) and xs.min() >= max(bx0, at[1] - 32) and xs.max() < min(bx1, at[1] + 192)) or stop(f'region {r} leaves the scored map')
        out.append(float(px.rank_in(sb, sm[ys - by0, xs - bx0]).mean()))
    return out
def score_reader(px, a2, torch, P, m, nm, z, H_, K, only=None):
    D_ = type('D', (), dict(V=staticmethod(lambda nm_: P.sv[P.names.index(nm_)]), P=staticmethod(lambda nm_: P.pap[P.names.index(nm_)]))); vers = only or VER; X = np.full((len(vers), len(REG), len(H_)), np.nan)
    for w in sorted(set(int(x) for x in z['hw'])):
        st = px.norm_stats(D_, [P.names[w]], {})[0]; c = np.load(cache_file(nm, w)); np.allclose(c['st'], st) or stop('cache of another normalisation')
        S = [(torch.from_numpy(c['mu'][k_]), torch.from_numpy(c['var'][k_])) for k_ in (0, 1)]; V = np.asarray(P.sv[w]); G = FI.stem_map(m, FI.prep(V, st), S); sb = c['sb']
        for i in [i for i, h in enumerate(H_) if h['hw'] == w]:
            h = H_[i]; k = K[h['q']]; ev, _, info = versions(V, h, k); at = tile_at(h, k, V.shape[1])
            for v, nv in enumerate(vers):
                if isinstance(ev[nv], str): continue
                X[v, :, i] = score_regions(px, m, V, st, S, G, sb, at, ev[nv], info['regions'])
        del G
    return X
def run(a):
    os.path.exists(CHECKED) or stop('no CHECKED_EXT2_TPLANT.txt'); filed(); pins(); px, a2, torch = E.frozen(); P = cg5.Pack(E.PACK, 0, 'train'); z, H_ = load_items(); _, K = E.load_props(type('A', (), dict(out=EF)))
    rd = [n for n in CELLS[0] + CELLS[1] if n.split('__')[-1][1:] in os.environ['TP_READERS'].split(',')]; nms, load = readers(px, a2, torch, rd); assert_split(P, sorted(set(int(x) for x in z['hw'])))
    for nm in nms:
        f = f'{OUT}/TP__{nm}.npz'
        if os.path.exists(f): print('done already', nm, flush=True); continue
        m = load(nm); t = time.time(); X = score_reader(px, a2, torch, P, m, nm, z, H_, K)
        np.savez(f + '.tmp.npz', X=X, regions=np.array(REG), meta=json.dumps(dict(reader=nm, code=E.md5f(os.path.abspath(__file__)), items=E.md5f(f'{OUT}/TP_ITEMS.npz'), sec=time.time() - t, foot=YC.foot()))); os.replace(f + '.tmp.npz', f)
        print(f'SAVED {nm}: {len(H_)} hosts x {len(VER)} versions, {time.time() - t:.0f} s, peak {YC.foot()} (scores not printed)', flush=True)
def recheck(a):
    """(126) section 5: reader s131 alone, BARE and LETTER_0.75 re-scored; only difference statistics are printed"""
    filed(); pins(); px, a2, torch = E.frozen(); P = cg5.Pack(E.PACK, 0, 'train'); z, H_ = load_items(); _, K = E.load_props(type('A', (), dict(out=EF))); nms, load = readers(px, a2, torch, [CELLS[0][0]])
    sv = np.load(f'{OUT}/TP__{CELLS[0][0]}.npz'); only = ('BARE', 'LETTER_0.75'); X = score_reader(px, a2, torch, P, load(nms[0]), nms[0], z, H_, K, only)
    d = np.abs(X - sv['X'][[VER.index(v) for v in only]]); n = int((d > 1e-6).sum()); txt = f'RECHECK {CELLS[0][0]} alone, {only}: largest difference {np.nanmax(d):.3g}; {n} of {d.size} differ by > 1e-6 -> {"EXACT" if n == 0 else "STOP"}'
    print(txt, flush=True); open(f'{OUT}/RECHECK.txt', 'w').write(txt + f'\nsaved scores md5 {E.md5f(f"{OUT}/TP__{CELLS[0][0]}.npz")}\n')
# ---------------------------------------------------------------- lines (one reading)
def lines(a):
    os.path.exists(CHECKED) or stop('no CHECKED_EXT2_TPLANT.txt'); filed(); import proof3d as Q; z, H_ = load_items()
    rc = open(f'{OUT}/RECHECK.txt').read() if os.path.exists(f'{OUT}/RECHECK.txt') else ''; 'EXACT' in rc or stop('the alone re-score is missing or not exact')
    f131 = f'{OUT}/TP__{CELLS[0][0]}.npz'; f'saved scores md5 {E.md5f(f131)}' in rc or stop('RECHECK.txt was made against another TP__s131 file')                 # the checker's advice
    itm = E.md5f(f'{OUT}/TP_ITEMS.npz'); all(json.loads(str(np.load(f'{OUT}/TP__{n}.npz')['meta']))['items'] == itm for c in (0, 1) for n in CELLS[c]) or stop('a score file was made on other items')
    Z = {c: [np.load(f'{OUT}/TP__{n}.npz') for n in CELLS[c]] for c in (0, 1)}; all(json.loads(str(x['meta']))['code'] == E.md5f(os.path.abspath(__file__)) for c in Z for x in Z[c]) or stop('other code')
    L6 = 1 - .025 / len(DOSES); GR = {'src': z['place'], 'host': z['hplace']}
    def est_of(x, by, lv=.975):
        pl = GR[by]; P_ = sorted(set(pl)); g_ = np.searchsorted(P_, pl); kk = np.isfinite(x).all(0); n = np.zeros((len(P_), 1)); np.add.at(n, (g_[kk], 0), 1)
        d = np.stack([np.bincount(g_[kk], weights=r[kk], minlength=len(P_)) / np.maximum(n[:, 0], 1) for r in x]); return Q.est(n, {'1B': np.where(n[:, 0] > 0, d, np.nan)[:, :, None]}, lv=lv)
    # (128)(a): delta = arm - BARE over the arm's own region (LETTER, WHOLE: K; ROT: ROTR; BLOB: BLOBR); 'at K' = over K
    own = lambda v: 'ROTR' if v.startswith('ROT') else 'BLOBR' if v.startswith(('BLOB', 'LOOK3BLOB')) else 'K'
    dl = lambda c, v, r=None: np.stack([x['X'][VER.index(v), REG.index(r or own(v))] - x['X'][0, REG.index(r or own(v))] for x in Z[c]])     # (readers, hosts)
    ln = lambda e: f'{e[0]:+.4f} [{e[0] - e[1]:+.4f}, {e[0] + e[1]:+.4f}] ({e[2]:.1f} eff.)'; both = lambda x, lv=.975: (est_of(x, 'src', lv), est_of(x, 'host', lv))
    b2 = lambda E2: f'source places {ln(E2[0])}; host places {ln(E2[1])}'; lo = lambda E2: min(e[0] - e[1] for e in E2); hi = lambda E2: max(e[0] + e[1] for e in E2)
    print(f'TEXTURE PLANTS (filed (128)): {len(H_)} bare fold-0 hosts (tx2\'s rule), EDIT-FREE (ii)\'s outlines; {len(set(GR["src"]))} source places, {len(set(GR["host"]))} host places; mode W; readers as seeds; '
          f'each arm scored over its own region, delta = arm - BARE there; dose words at two-sided {1 - 2 * (1 - L6):.2%} (Bonferroni over {len(DOSES)}), each word only if it holds resampling source places AND host places')
    pw = json.loads(str(z['power'])); RT = {v: np.nanmean([u[1][0] for u in pw[v]]) / max(np.nanmean([u[3][0] for u in pw[v]]), 1e-9) for v in VER[1:]}     # (129) E1: FINE signal / FINE rounding error
    weak = [v for v in VER[1:] if not v.startswith(('BUMP', 'MOVED')) and RT[v] < 2]
    print('  SEEN = these readers\' score moves for this change; it is not a statement about ink.'); print(f'  controls: g = 1 byte-identical and (128)(c) placement asserted on every host (items); {rc.splitlines()[0]}'); W = {}
    for g in DOSES:
        v = f'LETTER_{g:.2f}'; e1 = both(dl(0, v), L6); e2 = both(dl(0, v) - dl(0, f'BLOB_{g:.2f}'), L6)
        seen = 'SEEN AS INK' if lo(e1) > 0 else 'SEEN AS NOT-INK' if hi(e1) < 0 else 'NOT SEEN'
        spec = seen != 'NOT SEEN' and ((lo(e2) > 0 and lo(e1) > 0) or (hi(e2) < 0 and hi(e1) < 0)); W[g] = (seen, spec, e2[0][0])
        print(f'  g {g:.2f}: LETTER - BARE: {b2(e1)} -> {seen}' + (' (TOO WEAK TO SAY: FINE signal / rounding < 2)' if v in weak else '') + f'  [FINE signal / rounding: LETTER {RT[v]:.1f}, BLOB {RT[f"BLOB_{g:.2f}"]:.1f}, ROT {RT[f"ROT_{g:.2f}"]:.1f}, WHOLE {RT[f"WHOLE_{g:.2f}"]:.1f}]')
        print(f'          (LETTER - BARE) - (BLOB - BARE on its ellipse): {b2(e2)} -> {"LETTER-SPECIFIC" if spec else "NOT SHOWN LETTER-SPECIFIC (a texture reaction)" if seen != "NOT SEEN" else "no word (not seen)"}')
        print(f'          beside (95 %, source places): BLOB {ln(est_of(dl(0, f"BLOB_{g:.2f}"), "src"))}; ROT on rot90(K) {ln(est_of(dl(0, f"ROT_{g:.2f}"), "src"))}; WHOLE {ln(est_of(dl(0, f"WHOLE_{g:.2f}"), "src"))}; '
              f'LETTER - ROT {ln(est_of(dl(0, v) - dl(0, f"ROT_{g:.2f}"), "src"))}; LETTER - WHOLE {ln(est_of(dl(0, v) - dl(0, f"WHOLE_{g:.2f}"), "src"))}; at K: BLOB {ln(est_of(dl(0, f"BLOB_{g:.2f}", "K"), "src"))}, ROT {ln(est_of(dl(0, f"ROT_{g:.2f}", "K"), "src"))}')
    def slope(c):
        dd = np.stack([dl(c, f'LETTER_{g:.2f}') - dl(c, f'BLOB_{g:.2f}') for g in DOSES]); x_ = np.array(DOSES) - 1; x_ = x_ - x_.mean(); return np.tensordot(x_, dd, (0, 0)) / (x_ ** 2).sum()
    es = both(slope(0)); tr = 'RISES' if lo(es) > 0 else 'FALLS' if hi(es) < 0 else 'NOT SHOWN'; print(f'  DOSE TREND, slope of (LETTER - BLOB) on (g - 1), 95 %: {b2(es)} -> {tr}')
    l3 = est_of(dl(0, 'LOOK3_0.75'), 'src'); aud = not (l3[0] > 0)          # look 3's bare-twin line -.033 is BASE - edit (a drop): the edit RAISED the score; here + = raised
    print(f'  LOOK3 (look 3\'s fine_xy .25 edit) - BARE {ln(l3)} (host places {ln(est_of(dl(0, "LOOK3_0.75"), "host"))}); look 3\'s bare twins, as BASE - edit: -.033 [-.046, -.021] = a RISE -> '
          + ('AUDIT TRIGGER: the signs disagree; the pipeline is audited before the RESULT ((128)(d))' if aud else 'signs agree'))
    print('  report-only (95 %, source places): ' + '; '.join(f'{nm_} {ln(est_of(x_, "src"))}' for nm_, x_ in (('LOOK3BLOB - BARE (own ellipse)', dl(0, 'LOOK3BLOB_0.75')), ('LOOK3 - LOOK3BLOB', dl(0, 'LOOK3_0.75') - dl(0, 'LOOK3BLOB_0.75')),
          ('BUMP x1 - BARE', dl(0, 'BUMP_1')), ('BUMP x2.5 - BARE', dl(0, 'BUMP_2.5')), ('MOVED - BARE', dl(0, 'MOVED')), ('MOVED0 - BARE', dl(0, 'MOVED0')), ('MOVED - MOVED0', dl(0, 'MOVED') - dl(0, 'MOVED0')))))
    print('  cell 1 (RP 1A s121-s124), beside, source places:'); c1 = {}
    for g in DOSES:
        a1 = est_of(dl(1, f'LETTER_{g:.2f}'), 'src', L6); b1 = est_of(dl(1, f'LETTER_{g:.2f}') - dl(1, f'BLOB_{g:.2f}'), 'src', L6); c1[g] = b1[0]
        print(f'    g {g:.2f}: LETTER - BARE {ln(a1)}; LETTER - BLOB {ln(b1)}; WHOLE - BARE {ln(est_of(dl(1, f"WHOLE_{g:.2f}"), "src"))}; ROT - BARE {ln(est_of(dl(1, f"ROT_{g:.2f}"), "src"))}')
    print(f'    DOSE TREND {ln(est_of(slope(1), "src"))}; ' + '; '.join(f'{nm_} {ln(est_of(x_, "src"))}' for nm_, x_ in (('LOOK3 - BARE', dl(1, 'LOOK3_0.75')), ('BUMP x1 - BARE', dl(1, 'BUMP_1')), ('MOVED - BARE', dl(1, 'MOVED')), ('MOVED - MOVED0', dl(1, 'MOVED') - dl(1, 'MOVED0')))))
    print('  each reader alone, LETTER - BARE by dose (mean over hosts): ' + ' | '.join(f'{n.split("__")[-1]} ' + ' '.join(f'{np.nanmean(dl(c, f"LETTER_{g:.2f}")[i]):+.3f}' for g in DOSES) for c in (0, 1) for i, n in enumerate(CELLS[c])))
    for dn, gs, want in (('damp', [g for g in DOSES if g < 1], 'FALLS'), ('enhance', [g for g in DOSES if g > 1], 'RISES')):
        ok = [g for g in gs if W[g][0] == 'SEEN AS INK' and W[g][1] and np.sign(c1[g]) == np.sign(W[g][2]) and tr == want and f'LETTER_{g:.2f}' not in weak]     # (129): a tagged dose can't hand off alone
        print(f'  HAND-OFF, {dn}: ' + (f'NAMED to PAINTERS as a candidate paint arm (doses {ok}); it must still face (112)\'s bar' if ok else 'not named'))
    print('  power: FINE rms of the edit before rendering / FINE signal-to-rounding / clipped voxels (mean over hosts): ' + ', '.join(f'{v} {np.nanmean([u[1][0] for u in pw[v]]):.2f}/{RT[v]:.1f}/{sum(u[0] for u in pw[v])}' for v in VER[1:]) + f'; TOO WEAK TO SAY (ratio < 2): {weak or "none"}')
    print(f'  disclosed: MOVED on {sum(h["MOVED"] is not None for h in H_)} hosts, MOVED0 {sum(h["MOVED0"] is not None for h in H_)}, BUMP {sum(h["bump"] is not None for h in H_)}; meta {json.loads(str(z["meta"]))["drop"]}')
# ---------------------------------------------------------------- dry run: made-up input only
def dry(a):
    """made-up input only: bare sites of two 1A training windows (the judge items' first windows), made-up outlines (a cross, a ring, a slanted
    stroke + bar), reader s131 only. Checks: g = 1 byte-identity; (128)(c)'s asserts and the regions inside the scored map; BLOB's sum-w match; W path
    vs a full forward on the edited crop at K, rot90(K) and the ellipse; time per version by arm; the peak footprint"""
    pins(); px, a2, torch = E.frozen(); P = cg5.Pack(E.PACK, 1, 'train'); J = np.load(f'{LB}/judge/items/ITEMS.npz'); nms, load = readers(px, a2, torch, [CELLS[0][0]]); m = load(nms[0]); t0 = time.time()
    yy, xx = np.mgrid[:44, :36]; shapes = [(np.abs(yy - 22) < 3) | (np.abs(xx - 18) < 3), (np.abs(np.hypot(yy - 22, xx - 18) - 14) < 2.5), (np.abs(yy - 1.2 * xx) < 3) | (np.abs(yy - 40) < 3)]
    D_ = type('D', (), dict(V=staticmethod(lambda nm: P.sv[P.names.index(nm)]), P=staticmethod(lambda nm: P.pap[P.names.index(nm)]))); TV, CHK, IDM, EB, NV, SC = [], [], 0., 0., 0, []
    for wn in list(dict.fromkeys(str(x) for x in J['w']))[:2]:
        w = P.names.index(wn); ok = px.allow_of(P.t[w], P.pap[w]); okr = TX.okring(P, w); st = px.norm_stats(D_, [wn], {})[0]; tw = time.time(); V, S, G, mp, sb = E.wpass(px, m, P, w, st, torch); del mp; tw = time.time() - tw
        sites = [(y, x) for y in range(120, 800, 40) for x in range(120, 800, 40) if ok[y - 40:y + 90, x - 40:x + 90].all()][:3]
        for si, p in enumerate(sites):
            k = shapes[si % 3]; _, _, B, T, nr, lo, prh = TX.estimate(V, okr, p, k)
            if nr < TX.MINRING or lo: continue
            in_tile(p, k, V.shape[1]); (cy, cx), Kc, d, R = TX.geom(p, k, V.shape[1]); ii_, jj_ = np.nonzero(R); s = E.surface(prh)
            h = dict(at=p, s=s, ry=cy + ii_, rx=cx + jj_, MOVED=(T - B).astype(np.float32), MOVED0=None, bump=np.r_[np.zeros(6), [.2, .5, .8, .5, .2], np.zeros(6)].astype(float))
            IDM = max(IDM, identity_check(V, h, k)); ev, pw, info = versions(V, h, k, power=True); EB = max(EB, info['blob'], info['look3blob']); at = tile_at(h, k, V.shape[1]); row = {}
            for nv in VER:
                if isinstance(ev[nv], str): continue
                t = time.time(); row[nv] = score_regions(px, m, V, st, S, G, sb, at, ev[nv], info['regions']); TV.append((nv.split('_')[0], time.time() - t)); NV += 1
                if nv in ('LETTER_0.50', 'BLOB_1.50', 'ROT_0.50', 'WHOLE_1.50', 'MOVED'):
                    p_, s_ = YC.map_W(m, V, st, S, G, at, ev[nv]); by0, by1, bx0, bx1, _ = YC.box(at); cr = np.array(V[:, by0:by1, bx0:bx1]); wy, wx, val = ev[nv]; kk = (wy >= by0) & (wy < by1) & (wx >= bx0) & (wx < bx1)
                    cr[:, wy[kk] - by0, wx[kk] - bx0] = val[:, kk]; full = FI.forward(m, cr, st, S); CHK.append(max(float(np.abs(p_[ys - by0, xs - bx0] - full[ys - by0, xs - bx0]).max()) for ys, xs in info['regions'].values()))
            SC.append(row); a_ = {kk_: info[kk_] for kk_ in ('letter_core_has_K', 'rot_w_full_on_ROTR', 'rot_centroid', 'blob_centroid', 'whole_full_on_K', 'blobr_in_blob_core')}
            print(f'  site {p} of {wn}: surface {s:.1f}; sum w LETTER {info["sw_letter"]:.0f} BLOB {info["sw_blob"]:.0f} (err {info["blob"]:.4f}); asserts {a_}; FINE rms after rendering: '
                  + ', '.join(f'{v} {pw[v][2][0]:.2f}' for v in ('LETTER_0.90', 'LETTER_0.50', 'BLOB_0.50', 'ROT_0.50', 'WHOLE_0.50', 'LOOK3_0.75', 'BUMP_1')), flush=True)
        print(f'  window pass {tw:.0f} s (cached in the run)', flush=True); del G
    by = {}
    for nm_, t in TV: by.setdefault(nm_, []).append(t)
    tv = np.mean([t for _, t in TV]); per_reader = tv * len(VER) * 200 / 60; sd = lambda v, r: np.std([x[v][REG.index(r)] - x['BARE'][REG.index(r)] for x in SC])
    print(f'made-up input: {NV} versions on {len(SC)} made-up sites; g = 1 vs BARE max |diff| {IDM} (must be 0); BLOB sum-w error max {EB:.4f} (< .01); (128)(c) asserts passed on every site; '
          f'W path vs a full forward over the three regions max |d| {max(CHK):.2e} (< 1e-4)')
    print('spread of made-up deltas (sd over sites, s131; not a result): ' + ', '.join(f'{v}@{r} {sd(v, r):.3f}' for v, r in (('LETTER_0.50', 'K'), ('BLOB_0.50', 'BLOBR'), ('ROT_0.50', 'ROTR'), ('WHOLE_1.50', 'K'), ('LOOK3_0.75', 'K'))))
    print(f'time per version by arm (s): ' + ', '.join(f'{k_} {np.mean(v):.3f}' for k_, v in by.items()) + f'; mean {tv:.3f} -> ~{per_reader:.0f} min per reader at N = 200 (+ one stem pass per window, ~{tw:.0f} s); peak {YC.foot()}; total {time.time() - t0:.0f} s', flush=True)
    IDM == 0 and EB < .01 and max(CHK) < 1e-4 or stop('a dry-run check failed')
if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('cmd', choices=['dry', 'items', 'prep', 'run', 'recheck', 'lines']); a = p.parse_args(); dict(dry=dry, items=items, prep=prep, run=run, recheck=recheck, lines=lines)[a.cmd](a)

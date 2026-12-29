"""FE3.1 = train3arms16 ((208) bfa07515): train3arms15 ebc6a6be + ONE branch in duo_fe2: when MODE == 'FE3' and fe3 would raise its guard (fe3_bad, no rng), a new host (host letter fails) or a new partner and spot (placed partner fails) is drawn from the SAME stream; cap 20 per pair, each redraw printed, run total printed; bit-identical wherever the branch is not reached. FE2 / XQ untouched.
ARM FE3 (the test rules the test rules a70dade3, under (195) e64e8f3a / (196) 0c63f5dd): FE2's frozen recipe (train3arms12 8ad0b2f6 via train3arms14 ad45f354) with ONLY the depth placement replaced.
 s4 = round(E4), E4 = height() over the ring 11-20 px (window label 0) around the painted letter's K on a 160 px tile centred on K, on the bare host: lab depth depth.py 3a8b3d00 h_site()'s E4,
    read in full and re-typed here (the painter lab imports no LAB file); height() is train3arms11's (identical text in train3arms12). A ring < 200 px -> not painted (-1), as mr_s's None.
 Paint: layers s4 + (-1, 0, +1, +2) with amounts A_FE3 = (.0647, .1040, .1243, .1040) k (shares .163 / .262 / .313 / .262 at FE2's total .3971); nothing on other layers. k = F_FE3 x MX's strength / KREF_H.
 F_FE3 = .256 / FE3's E4-aligned sum over -1..+2 of (log mean over K of rendered - of bare, per layer) at F 1, seed 511, pinned before freeze ((197); 2 dp as (192)).
 Everything else is FE2's: own-support labels, faint donors sized as the store (FIT_W), m .76, FE's edge. CONTEXT ((202) f25582e1): FE3 adds NO neighbours (P_FE3 = 0: the donor-label fragments
    already give the fragment-inclusive context share .44 on seed 511); the neighbour coin is still drawn, so the rng streams are as before.
 Arms XH3 / XQ3 = XH / XQ with FE3's paint in place of FE2's.
ARMS RH, RQ, XH, XQ (the test rulese4eb's night cases; (190) ab354c21): train3arms12.py 8ad0b2f6 (FE2 final, byte for byte) with FOUR more arms; every other arm and mode unchanged.
 RH = train3arms13 f7ac8345's RH, the same lines: MB's real pool on half(src) = sorted(src)[::2].   RQ = the same on quarter(src) = sorted(src)[::4] (DS-quarter's base, case 3).
 XH (MIX-half, case 2) = RH's batch with its LAST 4 blank crops (slots 12..15) replaced by 2 FE2 swap pairs (FE2's frozen paint, MODE FE2, the swap pool's own stream rng([seed, 8686, k, i]) and Mix's augmentation);
    RH's 8 real-ink crops and its other 4 blank crops byte-identical.   XQ (MIX-quarter, case 3) = the same on RQ's batch.

 FE2 changes ONLY the swap pool's pair draw (Swap.duo -> duo_fe2 when MODE == 'FE2'); the real-ink and blank crops of the Mix are train3mix's real pool, untouched, and the pair draw keeps its own stream rng([seed, 8686, k, i]).
 (1) NO PAIR CUT: each letter's own paint support supp(K) = {sd_K < 11} (w_fe(K) > 0) replaces the store mask m in the label logic: ea = K_a & ~supp_b, eb = K_b & ~supp_a & blank; K_b's bbox is placed
     uniformly where it lies whole inside the tile (11 px margin), up to 300 tries a partner, until K_b is whole on blank and no K pixel lies in the other letter's support ((192) 2 step 1: K-K >= 11 px),
     so eb = K_b, ea = K_a: no K pixel cut, no paint on label 0. (192) 2 step 2: partners kept with probability min P / P(fit | K-area quintile) (FIT_E / FIT_P, seed 511), up to 40 partners a letter,
     so the placed partners follow the faint store's size distribution.
 (2) DEPTH: amounts A_FE2 = (.0571, .1181, .1350, .0869) k on round(s) + 0..3 (RESULT_BASICS 980c6b92's - mean NEAR shape .044 : .091 : .104 : .067 at R_W's s+0..s+3 mass .3971), nothing on other layers;
     per voxel a_z = k A_o mo_z (hugsub.delta's units: mo_z = the bare host's mean over m at layer z), k = F_FE2 x MX's letter strength / KREF_H; F_FE2 ((192) 1) = .110 / FE2's core dose at F 1
     (basics' dose statistic, seed 511's training draws), rounded to 2 decimals and written in before freeze.
 (3) SIZE: every paint draw (letter, partner, neighbour) from the FAINT bin only (CMIX (1, 0, 0) -> cumulative (1, 1)).
 (4) CONTEXT: a letter whose K canvas (bbox +- 24 px) holds no host real ink (window label > 0 and != 255: the label is a component-ID map, the checker 22:54) gets, with probability (.44 - CTX_Q) / (1 - CTX_Q), a NEIGHBOUR: a second faint donor's K placed so that its edge distance
     to the letter's K equals d, d drawn from TR2 (i)'s 198 measured nearest-ink distances (BASICS.json 340d2d71, d_K_other_ink, non-nan); outside the other letter's canvas; painted by fe2 IDENTICALLY in both views
     (the letter's s), its paint zeroed on K_a and K_b (the labels and label-0 shams untouched); label 255 (unchanged). CTX_Q = the share of FE2's painted letters with host real ink in the K canvas, MEASURED on seed 511's training draws at the final placement (diag_fe2.py; measure_ctxq.py's earlier reading was on the pre-fix placement) and written in before freeze; the gate runs on seed 512.
 (5) TEXTURE m = M_FE2 = .76 (RESULT_BASICS' matched-site dCV per unit rise; replaces GAPFILL's .47, disclosed).
 (6) EDGE: FE's w (XS_FE / YS_FE, (185)) from each letter's own K, unchanged (no LABELS OFFSET word at freeze).
ARM FS = FLATS (the test rulesab466a, a (176) candidate; DRAFT until the judge rules its PF0_FSREAD): train3arms6.py 20b2bc0d with ONE more mode, FS; every other mode unchanged.
 FS = H1 with the relief set to 0: R_W's s+0..s+3 mass .3971 on the FLAT layers round(s) + 1 / + 2 as (.1867, .2104), inside MX's mask (w = 1), dose k = MX's strength / KREF_H (as H1);
   hugsub.delta with rho = 0 puts each amount whole on one layer (no partial volume), m_o = the mean over K of the bare host at that layer. Nothing else.
ARM H1 = HUG1s (the test rules cd57afe2, REAL TESTS FIRST; DRAFT until the judge rules its PF0_H1READ): train3arms5.py 92d23766 with ONE more mode, H1; every other mode unchanged.
 H1 = the surface-following sub-layer ink of hugsub.py (the painter lab's re-implementation of hugpaint 276eb3e2, bridged by its owner's pack): R_W's s+0..s+3 mass .3971 on offsets +1 / +2
   (.1867, .2104) at the continuous layer round(s) + rho(x) + o, rho = the host view's OWN full-h relief (train3arms4.height, SIG 2, minus its mean over the core of m, +-6), inside m
   (MX's paint mask, w = 1 as MR), dose k = MX's letter strength / KREF_H (= MR's fitted KREF_R 21.7646: k = 1 is the mean letter). Its RESULT says COARSE relief (SIG 2 height), not fibre-scale.
ARM M2 = MR2 (unfiled when written; the test rulesb36408e, the judge 11:3x, the lead 11:35): train3arms4.py 2378b66b (MR, frozen in mr_pkg_1129) with ONE more mode, M2. Every other mode is unchanged, byte for byte in what it renders.
 M2 = MR's additive R_W brightness (same s, same k, same layers) PLUS the host's OWN detail in two bands, scaled inside the paint mask m at each in-volume layer z = round(s) + o, o = -3..+8:
     FINE = x - G1.2 x, MIDDLE = G1.2 x - G3.31 x (2-D per layer; realism.py a5c7625d's bands),
     x'[z] = x[z] + k R_W[o] mean_m x[z] + k (G_F[o] - 1) FINE[z] + k (G_M[o] - 1) MIDDLE[z]   inside m (FINE, MIDDLE of the unedited host); the host unchanged outside m. No noise is added.
     G_F / G_M: the painter lab's gains (the test rules / (156); data/teach/mr2/MR2_GAINS_F.npz fa5fc657 by mr2_cal.py), fitted on MR2's own training k draws so that the letter-averaged band log ratio equals T_W; gate_mr2 checks it on seed 512's training hosts.
     T_F / T_M = T_W (lab bench tw.py 6b375a83 -> TW.npz 9b0f1737, TW_PINNED ca7cbfc4): measured log ratios of band rms, letter CORE vs NEAR cores, on TR2 (i)'s letters.
     The band gain is 1 + k (G - 1), linear in k like the brightness (lab bench proposes the same; the judge to rule, both lanes follow).
     (135) section 1: the Gaussian high-pass is not idempotent, so a band scaled by exp(T) need not re-measure as exp(T); gate_mr2's band check measures it.
"""
import argparse, json, os, sys, time; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); from scipy import ndimage as ndi; import mr2paint as P2, hugsub as HS; import cv2, numpy as np, train3mix as X; L, T3, G, A, C = X.L, X.T3, X.G, X.A, X.C; M, stem3 = T3.M, T3.stem3; MAXD, SIG, SHAM, SHARE = 6., 2., 200, .40; ZZ = np.arange(17.)
def height(B):
    """depth of the writing interface per px: each layer smoothed by SIG px; the steepest change across layers on the side where the crop is darker outside (top 3 steps weighted), as paint_surface.py's EDGE; the map smoothed by SIG px once more"""
    hs = np.stack([cv2.GaussianBlur(np.asarray(x, np.float32), (0, 0), SIG) for x in B]); gr = np.diff(hs, axis=0); G = np.clip(gr if hs[:3].mean() < hs[-3:].mean() else -gr, 0, None); G = G * (G >= np.partition(G, -3, axis=0)[-3]); z = (G * (ZZ[:-1, None, None] + .5)).sum(0) / G.sum(0).clip(1e-6); return cv2.GaussianBlur(z.astype(np.float32), (0, 0), SIG)
def warp(E, h, m):
    """each px of E inside m moved in depth by h - mean(h over m), at most MAXD layers, linear, nothing beyond the 17 layers"""
    ys, xs = np.nonzero(m)
    if not len(ys): return E
    d = np.clip(h[ys, xs] - h[ys, xs].mean(), -MAXD, MAXD); c = E[:, ys, xs].astype(np.float64); zs = ZZ[:, None] - d[None]; i0 = np.floor(zs).astype(int); fr = zs - i0; n = np.arange(len(ys))[None]
    g = lambda k: np.where((k >= 0) & (k < 17), c[np.clip(k, 0, 16), np.broadcast_to(n, k.shape)], 0.); O = E.astype(np.float64).copy(); O[:, ys, xs] = g(i0) * (1 - fr) + g(i0 + 1) * fr; return O
def sham_at(s, w, ty, tx, key):
    """top-left corner of a 160 px piece of the same window, 200 px or more away, inside it"""
    r = np.random.default_rng([6161, *(int(q) + 1000 for q in key), ty, tx]); hw = s.v[w].shape[-1]
    for _ in range(200):
        y, x = (int(q) for q in r.integers(0, hw - 160 + 1, 2))
        if max(abs(y - ty), abs(x - tx)) >= SHAM: return y, x
    raise AssertionError('no sham place')
MODE = 'X'; LOG = None; R_Z = (.12830908, .14404386, .0769363, .01663337); KREF = None; BETA = None; P_R = (0.018293874164623025, 0.020549799831306226, 0.009577660218926809, 0.047882025446150056, 0.12830908459749923, 0.144043863441351, 0.07693629958818526, 0.01663336502052304, -0.012174643478778946, -0.024108503100826684, -0.03391058037971584, -0.009040509908558425); OFF_R = -3;      # R_W, lab bench RW.npz ad299587 (rw.py 2d729a42), offsets -3..+8 from round(s); the [1,2,1] blur of R_Z failed gate (c) against it (s+0 .0321 vs .0479; s+1 .1002 vs .1283)
KREF_R = None; BETA_R = 0.      # MR's constants: (147) 40c07411 rules a purely ADDITIVE rise (BETA_R 0); P_R / OFF_R become lab bench's R_W at round(s) + OFF_R .. (pinned) if the blur fails gate (c); KREF_R written in before filing
def surface_ef(prof):
    """EDIT-FREE's surface rule (lab bench efree.surface, re-implemented; bridge_ef.py reproduces TPLANT's stored s exactly on 200 / 200 hosts): the layer step of steepest |rise| of the profile smoothed over layers, sub-layer by a parabola, + .5"""
    v = ndi.gaussian_filter1d(np.asarray(prof, float), 1.0); g = np.diff(v); k = int(np.clip(np.argmax(np.abs(g)), 1, len(g) - 2)); a, b, c = g[k - 1:k + 2]; den = a - 2 * b + c
    return k + .5 + (.5 * (a - c) / den if abs(den) > 1e-9 else 0.)
def s_ef(V, ok, p, k):
    """EDIT-FREE's ring rule, the SAME code as bridge_ef.s_ef (tx2.geom / estimate's ring): canvas = outline k at window position p + 28 px, clipped to the window; d = L2 distance from k;
    ring = 6 <= d <= 20 px and ok; profile = the ring's mean CT per layer; s = surface_ef(profile). A ring under 200 px (tx2's MINRING) -> None: the view is not painted (counted). No widening.
    ok = the window's blank label (pool label 0 = px.allow_of(t, pap) = tx2.okring's ok without an own letter; equality shown on the fold-0 windows by bridge_ef2.py). -> (s or None, ring px)"""
    H = V.shape[1]; y0, x0 = max(0, p[0] - 28), max(0, p[1] - 28); y1, x1 = min(H, p[0] + k.shape[0] + 28), min(H, p[1] + k.shape[1] + 28); Kc = np.zeros((y1 - y0, x1 - x0), bool)
    Kc[p[0] - y0:p[0] - y0 + k.shape[0], p[1] - x0:p[1] - x0 + k.shape[1]] = k; d = cv2.distanceTransform((~Kc).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    ring = (d >= 6) & (d <= 20) & ok[y0:y1, x0:x1]; n = int(ring.sum())
    if n < 200: return None, n
    return surface_ef(np.asarray(V[:, y0:y1, x0:x1], np.float64)[:, ring].mean(1)), n
def _mv(a, dy, dx, fill): o = np.full_like(a, fill); h, w = a.shape[-2:]; o[..., max(dy, 0):h + min(dy, 0), max(dx, 0):w + min(dx, 0)] = a[..., max(-dy, 0):h - max(dy, 0), max(-dx, 0):w - max(dx, 0)]; return o      # = run()'s moved, byte for byte
def pk_of(Kt, ty, tx):
    """an outline given on the 160 px tile at (ty, tx) -> (window position p of its bounding box, the outline cropped to that box)"""
    ys, xs = np.nonzero(Kt)
    if not len(ys): return None, None
    return (ty + int(ys.min()), tx + int(xs.min())), Kt[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
P_FE3 = 0.0      # (202) f25582e1: FE3's neighbour add probability = (195)'s formula with the fragment-inclusive q (.44 on seed 511, CTX_Q_FRAG_511) = 0; FE2 keeps .397
OFF_FE3 = (-1, 0, 1, 2); A_FE3 = (0.0647, 0.1040, 0.1243, 0.1040); F_FE3 = 1.36      # (197): diag_fe3.py on seed 511 at F 1 (DIAG_FE3_511.json acdfc2fd): E4-aligned sum -1..+2 = .1889 -> .256 / .1889 = 1.355 -> 1.36
def e4(V, ok, p, k):
    """(197) / depth.py 3a8b3d00 h_site's E4: height() on the 160 px tile centred on the outline k at window position p; mean over the ring 11-20 px of window label 0; None if the ring < 200 px"""
    H_, Wd = V.shape[1], V.shape[2]; cy, cx = p[0] + k.shape[0] // 2, p[1] + k.shape[1] // 2; ty, tx = int(np.clip(cy - 80, 0, H_ - 160)), int(np.clip(cx - 80, 0, Wd - 160)); h = height(np.asarray(V[:, ty:ty + 160, tx:tx + 160]))
    Kt = np.zeros((H_, Wd), bool); Kt[p[0]:p[0] + k.shape[0], p[1]:p[1] + k.shape[1]] = k; Kt = Kt[ty:ty + 160, tx:tx + 160]; d = cv2.distanceTransform((~Kt).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    ring = (d >= 11) & (d <= 20) & ok[ty:ty + 160, tx:tx + 160]
    return float(h[ring].mean()) if ring.sum() >= 200 else None
def s4_of(s, w, ty, tx, i, key):
    """FE3's two surfaces for one pair (rounded E4 layers, -1 = not painted), in mr_s's form: view a = letter i's K at its own place; view b = partner j's K moved by (dy, dx)"""
    j, dy, dx = (int(q) for q in key); V = s.v[w]; ok = np.asarray(s.lab[w]) == 0; out = []
    for Kt in (np.asarray(s.ink_.lab[i]) == 1, _mv(np.asarray(s.ink_.lab[j]) == 1, dy, dx, False)):
        p, k = pk_of(Kt, ty, tx); e = e4(V, ok, p, k) if p is not None else None; out.append((int(np.rint(e)) if e is not None else -1, 0))
    return out
def mr_s(s, w, ty, tx, i, key):
    """MR's two surfaces for one pair (rounded layers, -1 = not painted) and ring sizes: view a = letter i's outline K at its own place; view b = partner j's outline moved by (dy, dx), as kb in run()"""
    j, dy, dx = (int(q) for q in key); V = s.v[w]; ok = np.asarray(s.lab[w]) == 0; out = []
    for Kt in (np.asarray(s.ink_.lab[i]) == 1, _mv(np.asarray(s.ink_.lab[j]) == 1, dy, dx, False)):
        p, k = pk_of(Kt, ty, tx); r = s_ef(V, ok, p, k) if p is not None else (None, 0); out.append((int(np.rint(r[0])) if r[0] is not None else -1, r[1]))
    return out
T_F = (0.04502548365303491, 0.05051933720424433, 0.03245566760375895, 0.03978294239468058, 0.0662172600809802, 0.09721736756836583, 0.0958478604036321, 0.06611124691470562, 0.03596361890257065, 0.025885858854596062, 0.0025059555973557792, -0.02521253204591126); T_M = (0.061471560111329746, 0.06417075514748238, 0.049451934980195476, 0.049981871306683655, 0.07925252238502054, 0.11146104399797474, 0.11747136034753865, 0.09496739153802615, 0.047453754498650545, 0.01245460061713931, -0.004293277094684747, -0.021625965595211554)      # T_W, lab bench TW.npz 9b0f1737 (tw.py 6b375a83), offsets -3..+8 = R_W's
G_F = (0.9901, 0.9988, 0.9801, 0.9981, 1.0058, 1.0238, 1.0082, 0.9774, 0.9974, 1.0396, 1.0145, 0.9753); G_M = (1.1353, 1.1398, 1.1161, 1.1102, 1.1769, 1.2427, 1.2629, 1.2194, 1.0998, 1.0084, 0.9844, 0.9681)      # the painter lab's recalibrated gains, the test rules / (156): MR2_GAINS_F.npz fa5fc657 (mr2_cal.py, training k draws, seed 511, 561 hosts); supersede (152)'s d85bb03f
KREF_2 = 21.705778138378307      # fitted 18 Dec 12:01 by gate_mr2.py 1c867eb8 --fit --beta0 on seed 511, 300 pairs, cell 0B (data/teach/mr2/MR2_FIT_511.json). M2's own KREF, fitted like KREF_R (the texture terms move the rendered mean a little)
def mr2(B, E, m, s_):
    """M2's change for one view: mr2paint.delta (THE shared MR2 paint function, (153) 3) with k = MX's letter strength / KREF_2, R_W at OFF_R, and the pinned gains G_F / G_M"""
    if not m.any() or s_ < 0: return np.zeros(B.shape, np.float64)
    k = float(np.asarray(E, np.float64)[:, m].sum(0).mean()) / KREF_2; return P2.delta(B, m, s_, k, P_R, OFF_R, G_F, G_M)[0]
KREF_H = 21.76462847309013      # H1's dose scale = MR's fitted KREF_R (MR_FIT_511 5eee70a4; k = 1 is the mean letter); HUG1s carries R_W's s+0..s+3 mass in R_W's ratio, so MR's scale is used, not refitted (disclosed)
def h1(B, E, m, s_):
    """H1's change for one view: hugsub.delta (HUG1s) with k = MX's letter strength / KREF_R, rho = the view's own relief over the core of m"""
    if not m.any() or s_ < 0: return np.zeros(B.shape, np.float64)
    k = float(np.asarray(E, np.float64)[:, m].sum(0).mean()) / KREF_H; c = HS.core_of(m); c = c if c.sum() >= 10 else m
    return HS.delta(B, m, m.astype(np.float64), s_, k, HS.relief(B, c)).astype(np.float64)
def fs(B, E, m, s_):
    """FS's change for one view: hugsub.delta (HUG1s' profile) with rho = 0, k = MX's letter strength / KREF_H"""
    if not m.any() or s_ < 0: return np.zeros(B.shape, np.float64)
    k = float(np.asarray(E, np.float64)[:, m].sum(0).mean()) / KREF_H; return HS.delta(B, m, m.astype(np.float64), s_, k, np.zeros(m.shape, np.float32)).astype(np.float64)
M_FM = 0.47      #
def fm(B, E, m, s_):
    """FS-m's change for one view: FS's change D (uniform a on each painted layer z inside m), with a fraction M_FM of it made multiplicative on the host's own structure:
    D'[z] = D[z] * ((1 - M_FM) + M_FM * B[z] / mean(B[z] over m)) inside m. The mean over m of the factor is 1, so each layer's added total equals FS's exactly; nothing random, no other layer"""
    D = fs(B, E, m, s_)
    if not D.any(): return D
    Bf = np.asarray(B, np.float64)
    for z in np.nonzero(np.abs(D).reshape(D.shape[0], -1).max(1) > 0)[0]:
        mo = float(Bf[z][m].mean()); (mo > 0 and not np.any(D[z][~m])) or (_ for _ in ()).throw(AssertionError('FS-m: layer mean not positive, or FS painted outside m'))
        D[z][m] = D[z][m] * ((1 - M_FM) + M_FM * Bf[z][m] / mo)
    return D
XS_FE = (-7, -5, -3, -1, 1, 3, 5, 7, 11)      # FE's edge profile, PINNED by the test rulesfa35 from RESULT_REALISM2 1103678a's TR2 (i) EDGE table (REAL - NEAR, net of the ring .013, over the deep .108)
YS_FE = (1, .833, .769, .667, .583, .500, .389, .269, 0)
def w_fe(m):
    """w(sd) = np.interp(sd, XS_FE, YS_FE), sd = dout - din from the paint mask m, cv2 L2 precise distance transforms exactly as realism2.geom (din on the 1-padded mask)"""
    K = np.asarray(m, bool); din = cv2.distanceTransform(np.pad(K, 1).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]; dout = cv2.distanceTransform((~K).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    return np.interp(dout.astype(np.float64) - din.astype(np.float64), XS_FE, YS_FE)
def fe(B, E, m, s_, K):
    """FE's change for one view ((185)): on each layer z that FM paints, D_FE[z] = c_z w ((1 - M_FM) + M_FM B[z] / mean_w B[z]) over the support w > 0 (mean_w = the w-weighted mean),
    with c_z so that the layer's added total equals FM's (= FS's): brightness moved outward, none added; nothing random; no other layer.
    CHOICE (B') of (185): sd is measured from the view's LABEL outline K (REALISM2's frame), not from the dilated paint mask m; the DOSE is FM's per voxel, a_z = FM's layer total / |m|,
    so D_FE[z] = a_z w ((1 - .47) + .47 B[z] / mean_w B[z]): the deep level equals FM's, the fall-off is REAL's from K; the total is NOT kept"""
    D = fm(B, E, m, s_)
    if not D.any(): return D
    K = np.asarray(K, bool); K.any() or (_ for _ in ()).throw(AssertionError('FE: empty label outline')); w = w_fe(K); sup = w > 0; Bf = np.asarray(B, np.float64); O = np.zeros(B.shape, np.float64)
    for z in np.nonzero(np.abs(D).reshape(D.shape[0], -1).max(1) > 0)[0]:
        T = float(D[z].sum()); mw = float((w[sup] * Bf[z][sup]).sum() / w[sup].sum()); (mw > 0) or (_ for _ in ()).throw(AssertionError('FE: weighted layer mean not positive'))
        f = w[sup] * ((1 - M_FM) + M_FM * Bf[z][sup] / mw); O[z][sup] = (T / float(np.asarray(m, bool).sum())) * f      # (B'): FM's per-voxel dose a_z = T / |m|, not its total
    return O
def mr(B, E, m, s_):
    """MR's change for one view: k P_R[d] (host mean in m + BETA_R fine detail, BETA_R = 0) at s_ + OFF_R + d inside m, s_ = mr_s's rounded EDIT-FREE surface (-1: not painted); layers outside the volume skipped ((150))"""
    O = np.zeros(B.shape, np.float64)
    if not m.any() or s_ < 0: return O
    Bf = B.astype(np.float64); k = float(np.asarray(E, np.float64)[:, m].sum(0).mean()) / KREF_R
    for d, p in enumerate(P_R):
        z = s_ + OFF_R + d
        if 0 <= z < 17: g = cv2.GaussianBlur(Bf[z], (0, 0), 1.2); O[z][m] = (k * p * (Bf[z][m].mean() + BETA_R * (Bf[z] - g)))[m]
    return O
#      # KREF: MX's MEAN letter-mean summed change over gate_mm.py's sample; BETA: (145)'s fit; both written in before filing
def mm(B, E, m):
    """MM's change for one view: the host's layers s+1..s+4 times k R_Z inside m (float64, added to B as MX's E is)"""
    O = np.zeros(B.shape, np.float64)
    if not m.any(): return O
    Bf = B.astype(np.float64); s_ = int(np.rint(height(B)[m].mean())); k = float(np.asarray(E, np.float64)[:, m].sum(0).mean()) / KREF
    for d, r in enumerate(R_Z, 1):
        if 0 <= s_ + d < 17: g = cv2.GaussianBlur(Bf[s_ + d], (0, 0), 1.2); O[s_ + d][m] = (k * r * (g + BETA * (Bf[s_ + d] - g)))[m]
    return O
# PINS written 18 Dec 23:1x from diag_fe2.py on seed 511's training draws at the final placement code (DIAG_FE2_511.json 314864d7): CTX_Q .1300 (SE .0137, 600 letters; add probability (.44 - .13) / .87 = .356);
# F_FE2 = .110 / FE2's core dose at F 1 (.068, 600 views) = 1.616 -> 1.62 ((192) 1). All views' mean K area there 1 264 px.
M_FE2 = 0.76; A_FE2 = (0.0571, 0.1181, 0.1350, 0.0869); REACH_FE2 = 11; CTX_Q, CTX_T = 0.13, 0.44; F_FE2 = 1.62; PI_NB = 0.897; FIT = None; FIT_E = (338.0, 728.0, 1201.0, 1944.4); FIT_P = (1.0, 1.0, 0.9583, 0.7742, 0.2676); FIT_W = tuple(min(FIT_P) / p_ for p_ in FIT_P);      # (192) 2 step 2: measure_fit.py, seed 511 (FIT_511.json): faint store K-area quintile edges, P(fit | quintile); a partner is kept with probability min P / P(fit | its quintile)
CTX_M = 24; CM_FE2 = np.array([1., 1.])      # (189) 2 (2)-(5)
CTX_D = (24.0208, 23.0000, 20.0000, 20.0000, 5.3852, 5.3852, 34.4384, 8.0623, 20.0000, 20.0000, 31.1127, 31.1127, 4.0000, 29.6985, 7.6158, 31.1127, 31.1127, 16.4012, 14.3178, 11.0000, 11.0000, 10.0000, 9.0554, 18.0000, 25.0599, 18.0000, 15.0000, 7.6158, 7.6158, 25.0799, 19.6469, 10.0000, 39.5980, 8.0000, 10.0000, 31.6228, 31.6228, 11.0000, 3.6056, 17.6918, 9.4340, 15.8114, 15.0000, 15.0000, 7.0000, 14.1421, 5.8310, 18.6011, 17.0000, 34.3657, 38.1838, 15.8114, 40.3113, 20.6155, 20.6155, 23.1948, 23.1948, 19.6469, 8.9443, 8.9443, 12.0000, 28.2312, 30.3645, 34.6554, 39.9625, 20.0000, 20.0000, 16.0312, 18.7883, 8.0000, 12.5300, 12.5300, 3.6056, 15.0000, 21.4009, 8.0000, 8.0000, 13.0000, 13.0000, 9.0000, 24.4131, 32.5269, 7.0000, 39.3954, 23.7697, 26.1725, 11.0000, 11.0000, 13.4164, 13.4164, 15.0000, 5.3852, 35.3553, 12.7279, 15.2315, 26.4008, 21.5407, 21.5407, 9.4868, 3.0000, 13.0384, 15.2971, 7.0711, 7.6158, 25.4558, 3.6056, 3.0000, 36.6197, 22.6274, 12.0000, 12.0000, 22.6274, 21.9317, 16.4924, 13.6015, 5.0000, 25.4951, 25.4951, 3.0000, 4.4721, 4.4721, 22.2036, 10.0000, 22.2036, 32.2025, 7.0000, 7.0000, 18.3848, 11.6619, 11.6619, 3.0000, 32.2025, 17.0000, 9.4340, 17.0000, 38.4708, 20.0000, 33.1210, 3.0000, 24.0832, 20.8806, 36.0694, 6.3246, 10.0000, 3.0000, 10.0000, 18.3848, 23.1948, 13.0384, 5.0000, 5.0000, 3.0000, 3.0000, 24.0000, 7.0000, 3.0000, 20.6155, 3.0000, 21.0238, 11.0454, 16.0000, 19.0000, 28.6007, 30.4138, 28.6007, 15.0000, 3.0000, 3.0000, 3.0000, 27.5862, 5.0990, 11.0000, 29.5296, 22.0000, 7.8102, 26.0192, 20.0998, 3.0000, 3.0000, 3.0000, 3.0000, 3.0000, 11.1803, 3.0000, 19.1050, 18.0000, 36.0694, 10.8167, 23.0000, 20.5183, 18.1108, 18.1108, 8.4853, 9.0000, 8.4853, 9.0000, 25.0599, 13.0000)      # (189) 2 (4): TR2 (i)'s 198 nearest-other-ink distances from K (RESULT_BASICS' BASICS.json 340d2d71, real[].d_K_other_ink, non-nan, in file order)
def supp(K): return w_fe(K) > 0      # a letter's own paint support {sd_K < 11}
def canvas(K):
    """K's bounding box +- CTX_M px on the 160 px tile (BASICS' real canvas)"""
    ys, xs = np.nonzero(K); c = np.zeros(K.shape, bool); c[max(ys.min() - CTX_M, 0):ys.max() + CTX_M + 1, max(xs.min() - CTX_M, 0):xs.max() + CTX_M + 1] = True; return c
def fe2(B, E, m, s_, K):
    """FE2's change for one view: on layers z = s_ + o, o = 0..3: k A_FE2[o] mo_z w ((1 - M_FE2) + M_FE2 B[z] / mean_w B[z]) over supp(K); k = MX's letter strength / KREF_H; mo_z = mean of the bare host over m at z"""
    if not np.asarray(m, bool).any() or s_ < 0: return np.zeros(B.shape, np.float64)
    K = np.asarray(K, bool); K.any() or (_ for _ in ()).throw(AssertionError('FE2: empty label outline')); m = np.asarray(m, bool)
    F_FE2 is not None or (_ for _ in ()).throw(AssertionError('FE2: F_FE2 not written in'))
    k = F_FE2 * float(np.asarray(E, np.float64)[:, m].sum(0).mean()) / KREF_H; w = w_fe(K); sup = w > 0; Bf = np.asarray(B, np.float64); O = np.zeros(B.shape, np.float64)
    for o, A in enumerate(A_FE2):
        z = int(s_) + o
        if not 0 <= z < B.shape[0]: continue
        mo = float(Bf[z][m].mean()); mw = float((w[sup] * Bf[z][sup]).sum() / w[sup].sum()); (mw > 0) or (_ for _ in ()).throw(AssertionError('FE2: weighted layer mean not positive'))
        O[z][sup] = k * A * mo * w[sup] * ((1 - M_FE2) + M_FE2 * Bf[z][sup] / mw)
    return O
def fe3(B, E, m, s_, K):
    """FE3's change for one view: fe2's form with layers s_ + OFF_FE3 and amounts A_FE3, k = F_FE3 x MX's letter strength / KREF_H"""
    if not np.asarray(m, bool).any() or s_ < 0: return np.zeros(B.shape, np.float64)
    K = np.asarray(K, bool); K.any() or (_ for _ in ()).throw(AssertionError('FE3: empty label outline')); m = np.asarray(m, bool)
    F_FE3 is not None or (_ for _ in ()).throw(AssertionError('FE3: F_FE3 not written in'))
    k = F_FE3 * float(np.asarray(E, np.float64)[:, m].sum(0).mean()) / KREF_H; w = w_fe(K); sup = w > 0; Bf = np.asarray(B, np.float64); O = np.zeros(B.shape, np.float64)
    for o, A in zip(OFF_FE3, A_FE3):
        z = int(s_) + o
        if not 0 <= z < B.shape[0]: continue
        mo = float(Bf[z][m].mean()); mw = float((w[sup] * Bf[z][sup]).sum() / w[sup].sum()); (mw > 0) or (_ for _ in ()).throw(AssertionError('FE3: weighted layer mean not positive'))
        O[z][sup] = k * A * mo * w[sup] * ((1 - M_FE2) + M_FE2 * Bf[z][sup] / mw)
    return O
def fe2x(B, E, m, s_, K): return (fe3 if MODE == 'FE3' else fe2)(B, E, m, s_, K)
REDRAW_CAP = 20; REDRAWS = [0]      # (208) bfa07515, FE3.1: the branch-only redraw (FE3 mode only), run total printed at the end of every run
def fe3_bad(B, m, s_, K):
    """True exactly where fe3(B, E, m, s_, K) would raise 'FE3: weighted layer mean not positive' (same tests, same order; no rng)"""
    if not np.asarray(m, bool).any() or s_ < 0: return False
    K = np.asarray(K, bool)
    if not K.any(): return False
    w = w_fe(K); sup = w > 0; Bf = np.asarray(B, np.float64)
    for o in OFF_FE3:
        z = int(s_) + o
        if 0 <= z < B.shape[0] and not float((w[sup] * Bf[z][sup]).sum() / w[sup].sum()) > 0: return True
    return False
def put2(s, B, i, e, ma, Eb, mb, w, ty, tx, key):
    """-> the two views, uint8. MODE X = MX's own lines, byte for byte. LOG (gates only) gets what was put in"""
    bmn = MODE == 'MN' and np.random.default_rng([6262, i, *(int(q) + 1000 for q in key), ty, tx]).random() < SHARE      # MN outside its common-field pairs renders exactly as MX (gate (a) of (120) 2)
    if MODE == 'X' or MODE == 'MN' and not bmn:
        o = s.ink_.crop(B, i, e), np.clip(np.rint(B.astype(np.float32) + Eb), 0, 255).astype(np.uint8)
        if LOG is not None: Ea = np.zeros(B.shape); Ea[:, ma] = e; h = height(B); LOG.append(dict(B=np.asarray(B), Ea=Ea, Eb=np.asarray(Eb, float), ma=ma, mb=mb, K=s.ink_.lab[i] == 1, h=h, hs=None, b=False, w=s.w[w], **dict(zip(('s', 'na', 'sb', 'nb'), (v for x in mr_s(s, w, ty, tx, i, key) for v in x)))))      # MR's surfaces for this pair (gates only: MR's fit renders MX's draws)
        return o
    Ea = np.zeros(B.shape, np.float64); Ea[:, ma] = e; Eb = Eb.astype(np.float64); h = hs = height(B)
    if MODE in ('MM', 'MR', 'M2', 'H1', 'FS', 'FM', 'FE'):
        if MODE == 'MM' and not (KREF and BETA is not None): raise AssertionError('MM: KREF / BETA not set')
        if MODE == 'MR' and not (KREF_R and BETA_R is not None): raise AssertionError('MR: KREF_R / BETA_R not set')
        if MODE == 'M2' and not KREF_2: raise AssertionError('M2: KREF_2 not set')
        if MODE == 'MM': Ea, Eb = mm(B, Ea, ma), mm(B, Eb, mb); sa_, sb_ = (int(np.rint(h[x].mean())) if x.any() else -1 for x in (ma, mb)); na_ = nb_ = None
        else:
            (sa_, na_), (sb_, nb_) = mr_s(s, w, ty, tx, i, key); f_ = mr if MODE == 'MR' else mr2 if MODE == 'M2' else h1 if MODE == 'H1' else fs if MODE == 'FS' else fm if MODE == 'FM' else fe; Ea0, Eb0 = Ea, Eb
            if MODE == 'FE': j_, dy_, dx_ = (int(q) for q in key); Ka, Kb = np.asarray(s.ink_.lab[i]) == 1, _mv(np.asarray(s.ink_.lab[j_]) == 1, dy_, dx_, False); Ea, Eb = fe(B, Ea, ma, sa_, Ka), fe(B, Eb, mb, sb_, Kb)      # the labels exactly as mr_s builds them
            else: Ea, Eb = f_(B, Ea, ma, sa_), f_(B, Eb, mb, sb_)
        if LOG is not None: LOG.append(dict(B=np.asarray(B), Ea=Ea, Eb=Eb, ma=ma, mb=mb, K=s.ink_.lab[i] == 1, h=h, hs=None, b=False, w=s.w[w], s=sa_, sb=sb_, na=na_, nb=nb_, **(dict(Ea0=Ea0, Eb0=Eb0) if MODE == 'M2' else dict(Ka=Ka, Kb=Kb) if MODE == 'FE' else {})))      # Ea0 / Eb0: MX's changes before M2 (gates only: the texture-free baseline)
        q = lambda E: np.clip(np.rint(B.astype(np.float64) + E), 0, 255).astype(np.uint8); return q(Ea), q(Eb)
    if MODE == 'MH': y, x = sham_at(s, w, ty, tx, (i, *key)); hs = height(s.v[w][:, y:y + 160, x:x + 160])
    if MODE != 'MN': Ea, Eb = warp(Ea, hs, ma), warp(Eb, hs, mb)
    b = MODE in ('MF', 'MN') and np.random.default_rng([6262, i, *(int(q) + 1000 for q in key), ty, tx]).random() < SHARE
    if b:                                                                                     # the common field, exact in whole grey levels: each view gets the other letter's summed change over the layers, spread evenly over the 17 layers (the remainder on randomly ranked layers per px)
        Ia, Ib = np.rint(Ea), np.rint(Eb); rk = np.random.default_rng([6363, i, *(int(q) + 1000 for q in key), ty, tx]).random(B.shape)
        def sp(Sm, P):
            """Sm (whole grey levels per px) over the 17 layers in proportion to the profile P (sums to 1): floors, then the remainder one level at a time to the layers with the largest fractions (ties by rk); exact per px"""
            a_ = np.abs(Sm)[None] * P[:, None, None]; fl = np.floor(a_); r = (np.abs(Sm) - fl.sum(0)).astype(int); o = np.argsort(-((a_ - fl) + 1e-6 * rk), axis=0).argsort(0); return np.sign(Sm)[None] * (fl + (o < r[None]))
        prof = lambda I, m: (lambda p: p / p.sum() if p.sum() > 0 else np.full(17, 1 / 17))(np.abs(I[:, m]).mean(1) if m.any() else np.ones(17))
        Ea, Eb = Ia + sp(Ib.sum(0).astype(int), prof(Ib, mb)), Ib + sp(Ia.sum(0).astype(int), prof(Ia, ma))
    if LOG is not None: LOG.append(dict(B=np.asarray(B), Ea=Ea, Eb=Eb, ma=ma, mb=mb, K=s.ink_.lab[i] == 1, h=h, hs=hs, b=b, w=s.w[w]))
    q = lambda E: np.clip(np.rint(B.astype(np.float64) + E), 0, 255).astype(np.uint8); return q(Ea), q(Eb)
def swapped(p, ink, px, seed):
    MIN = L.MIN
# --- learn3d.py 93c5c886's swap, copied by script; one line changed, marked ARMS
    un = lambda q, i: np.unpackbits(q[i]).reshape(160, 160).astype(bool); ids = ink.I[:, 2]; z = np.linspace(-1, 1, px.NL, dtype=np.float32)[:, None, None]; n = px.TR
    def moved(a, dy, dx, fill): o = np.full_like(a, fill); h, w = a.shape[-2:]; o[..., max(dy, 0):h + min(dy, 0), max(dx, 0):w + min(dx, 0)] = a[..., max(-dy, 0):h - max(dy, 0), max(-dx, 0):w - max(dx, 0)]; return o
    class Swap(type(p)):
        def neigh(s, r, KX, KY, box, B, sX, i, j):
            """(189) 2 (4): -> (K_n, D_n) or None: a faint donor's K at edge distance d from KX (d from CTX_D), outside KY's canvas, painted by fe2 at sX"""
            CTX_Q is not None or (_ for _ in ()).throw(AssertionError('FE2: CTX_Q not written in'))
            if (((box > 0) & (box != 255)) & ~cv2.dilate(KX.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & canvas(KX)).any() or r.random() >= (P_FE3 if MODE == 'FE3' else (CTX_T - CTX_Q) / ((1 - CTX_Q) * PI_NB)): return None      # (195) 1 e64e8f3a: PI_NB = seed 511's neighbour success per host-free attempt (measure_neigh, NEIGH_511 051fd578), pinned
            d = CTX_D[int(r.integers(len(CTX_D)))]; dX = cv2.distanceTransform((~KX).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE); cY = canvas(KY); cx0 = np.argwhere(KX).mean(0)
            for _ in range(12):
                q, f, _, _ = ink.use(r, False, CM_FE2)
                if ids[q] in (ids[i], ids[j]) or ink.sc[q] != ink.sc[i]: continue
                Kq0 = ink.lab[q] == 1; nq = int(Kq0.sum())
                if not nq: continue
                cq = np.argwhere(Kq0).mean(0)
                for _ in range(16):
                    th = r.random() * 2 * np.pi; u = np.array([np.sin(th), np.cos(th)])
                    for t in range(0, 140):
                        dy, dx = (int(v) for v in np.rint(cx0 + t * u - cq))
                        if max(abs(dy), abs(dx)) >= 160: break
                        Kq = moved(Kq0, dy, dx, False)
                        if Kq.sum() != nq or (Kq & KX).any(): continue
                        dm = float(dX[Kq].min())
                        if dm < d - 1: continue
                        if dm > d + 1 or (Kq & (cY | KY)).any() or (Kq & ~((box == 0) | (box == 255))).any(): break
                        mq = moved(un(ink.M, q), dy, dx, False); E = np.zeros((px.NL, 160, 160), np.float32); E[:, un(ink.M, q)] = np.asarray(f) * (ink.iqr[ink.w[i]] / ink.iqr[ink.w[q]])
                        return Kq, fe2x(B, moved(E, dy, dx, 0), mq, sX, Kq), d
            return None
        def duo(s, r):
            if MODE in ('FE2', 'FE3'): return s.duo_fe2(r)
            """-> crop with A, crop with B, labels of the first, labels of the second, bare crop, (window, class)"""
            for _ in range(400):
                i, e, _, _ = ink.use(r, False, px.CMIX); h = ink.I[i]; w = s.ix[ink.w[i]]; ty, tx = int(h[7]), int(h[8]); t = ink.lab[i]; ma = un(ink.M, i); box = s.lab[w][ty:ty + 160, tx:tx + 160]; blank = np.where(t == 255, box == 0, t == 0) | (t == 1)
                for _ in range(6):
                    j, f, _, _ = ink.use(r, False, px.CMIX)
                    if ids[j] == ids[i] or ink.sc[j] != ink.sc[i]: continue
                    dy, dx = (int(q) for q in r.integers(-40, 41, 2)); mb0 = un(ink.M, j); kb = moved(ink.lab[j] == 1, dy, dx, False); mb = moved(mb0, dy, dx, False); ea, eb = (t == 1) & ~mb, kb & ~ma & blank
                    if ea.sum() < 2 * MIN or eb.sum() < 2 * MIN: continue
                    lab = np.full(s.lab[w].shape, 255, np.uint8); q = lab[ty:ty + 160, tx:tx + 160]; q[ea] = 1; q[eb] = 0; pick = np.flatnonzero(ea if r.random() < .5 else eb); a = np.array(divmod(int(pick[r.integers(len(pick))]), 160)) + (ty, tx)
                    for _ in range(30):
                        c = a - r.integers(-s.reach, n + s.reach, 2)
                        if (c < 0).any() or (c > px.HW - n).any(): continue
                        l = lab[c[0]:c[0] + n, c[1]:c[1] + n]
                        if (l == 1).sum() >= MIN and (l == 0).sum() >= MIN: break
                    else: continue
                    y, x = int(c[0]), int(c[1]); V = np.array(s.v[w][:, y:y + n, x:x + n]); B = s.v[w][:, ty:ty + 160, tx:tx + 160]; E = np.zeros((px.NL, 160, 160), np.float32); E[:, mb0] = np.asarray(f) * (ink.iqr[ink.w[i]] / ink.iqr[ink.w[j]]); ua, ub = put2(s, B, i, e, ma, moved(E, dy, dx, 0), mb, w, ty, tx, (j, dy, dx)); y0, x0, y1, x1 = max(y, ty), max(x, tx), min(y + n, ty + 160), min(x + n, tx + 160); g = lambda v: (v.astype(np.float32) - s.st[w][0]) / s.st[w][1]      # ARMS: the one change (ua, ub)
                    def put(u): v = V.copy(); v[:, y0 - y:y1 - y, x0 - x:x1 - x] = u[:, y0 - ty:y1 - ty, x0 - tx:x1 - tx]; return g(v)
                    return put(ua), put(ub), l.copy(), np.where(l == 255, 255, 1 - np.minimum(l, 1)).astype(np.uint8), g(V), (s.w[w], int(h[0]))
            raise AssertionError('no pair found')
        def duo_fe2(s, r):
            """FE2's pair ((189) 2): MX's duo with the faint bin only, own-support labels (no pair cut, no paint on label 0), FE2's paint and the context neighbours; crop placement as MX's"""
            nr = 0
            for _ in range(400):
                i, e, _, _ = ink.use(r, False, CM_FE2); h = ink.I[i]; w = s.ix[ink.w[i]]; ty, tx = int(h[7]), int(h[8]); t = ink.lab[i]; ma = un(ink.M, i); box = np.asarray(s.lab[w][ty:ty + 160, tx:tx + 160]); blank = np.where(t == 255, box == 0, t == 0) | (t == 1)
                Ka = np.asarray(t == 1)
                if Ka.sum() < 2 * MIN: continue
                Sa = supp(Ka)
                for _ in range(40):
                    j, f, _, _ = ink.use(r, False, CM_FE2)
                    if ids[j] == ids[i] or ink.sc[j] != ink.sc[i]: continue
                    Kb0 = np.asarray(ink.lab[j] == 1); nb0 = int(Kb0.sum())
                    if nb0 < 2 * MIN: continue
                    if FIT is None and r.random() >= FIT_W[int(np.searchsorted(FIT_E, nb0, 'right'))]: continue      # (192) 2 step 2 (off only while measure_fit measures P)
                    ys_, xs_ = np.nonzero(Kb0); hy, hx = int(ys_.max() - ys_.min()), int(xs_.max() - xs_.min())
                    if hy + 1 > 160 - 2 * REACH_FE2 or hx + 1 > 160 - 2 * REACH_FE2:
                        if FIT is not None: FIT.append((nb0, False))
                        continue
                    ok_ = False
                    for t_ in range(300):      # FIX (the painter lab 23:0x, disclosed): K_b's bbox placed uniformly where it lies whole inside the tile with an 11 px margin (no size selection by the tile); then on blank, supports disjoint
                        dy, dx = int(r.integers(REACH_FE2, 160 - REACH_FE2 - hy)) - int(ys_.min()), int(r.integers(REACH_FE2, 160 - REACH_FE2 - hx)) - int(xs_.min()); Kb = moved(Kb0, dy, dx, False)
                        if Kb.sum() != nb0 or (Kb & ~blank).any(): continue
                        Sb = supp(Kb)
                        if not (Sa & Kb).any() and not (Sb & Ka).any(): ok_ = True; break      # (192) 2 step 1: the no-cut minimum, no K pixel in the other letter's support (K-K >= 11 px)
                    if FIT is not None: FIT.append((nb0, ok_))      # (192) 2 step 2's measurement only (None in training)
                    if not ok_: continue
                    mb0 = un(ink.M, j); mb = moved(mb0, dy, dx, False); ea, eb = Ka & ~Sb, Kb & ~Sa & blank
                    lab = np.full(s.lab[w].shape, 255, np.uint8); q = lab[ty:ty + 160, tx:tx + 160]; q[ea] = 1; q[eb] = 0; pick = np.flatnonzero(ea if r.random() < .5 else eb); a = np.array(divmod(int(pick[r.integers(len(pick))]), 160)) + (ty, tx)
                    for _ in range(30):
                        c = a - r.integers(-s.reach, n + s.reach, 2)
                        if (c < 0).any() or (c > px.HW - n).any(): continue
                        l = lab[c[0]:c[0] + n, c[1]:c[1] + n]
                        if (l == 1).sum() >= MIN and (l == 0).sum() >= MIN: break
                    else: continue
                    y, x = int(c[0]), int(c[1]); V = np.array(s.v[w][:, y:y + n, x:x + n]); B = np.asarray(s.v[w][:, ty:ty + 160, tx:tx + 160]); E = np.zeros((px.NL, 160, 160), np.float32); E[:, mb0] = np.asarray(f) * (ink.iqr[ink.w[i]] / ink.iqr[ink.w[j]])
                    (sa_, _), (sb_, _) = (s4_of if MODE == 'FE3' else mr_s)(s, w, ty, tx, i, (j, dy, dx)); Ea = np.zeros(B.shape, np.float64); Ea[:, ma] = e
                    if MODE == 'FE3':      # (208) FE3.1 branch-only redraw: acts only where fe3 would raise; draws no rng itself
                        ba, bb = fe3_bad(B, ma, sa_, Ka), fe3_bad(B, mb, sb_, Kb)
                        if ba or bb:
                            nr += 1; REDRAWS[0] += 1; print(f'FE3 REDRAW {nr} in this pair, run total {REDRAWS[0]}: guard would fire on the {"host letter (new host drawn)" if ba else "placed partner (new partner and spot drawn)"}; host {i}, partner {j}, s {sa_} / {sb_}', flush=True)
                            nr <= REDRAW_CAP or (_ for _ in ()).throw(AssertionError(f'FE3: redraw cap {REDRAW_CAP} reached'))
                            if ba: break
                            continue
                    Da, Db = fe2x(B, Ea, ma, sa_, Ka), fe2x(B, moved(E, dy, dx, 0), mb, sb_, Kb); Dn = np.zeros(B.shape, np.float64); NB = []
                    for KX, KY, sX in ((Ka, Kb, sa_), (Kb, Ka, sb_)):
                        g_ = s.neigh(r, KX, KY, box, B, sX, i, j) if sX >= 0 else None
                        if g_ is not None: Dn += g_[1]; NB.append((g_[0], g_[2]))
                    Dn[:, Ka | Kb] = 0
                    qq = lambda D_: np.clip(np.rint(B.astype(np.float64) + D_), 0, 255).astype(np.uint8); ua, ub = qq(Da + Dn), qq(Db + Dn)
                    if LOG is not None: LOG.append(dict(B=B, Ea=Da, Eb=Db, En=Dn, ma=ma, mb=mb, Ka=Ka, Kb=Kb, Sa=Sa, Sb=Sb, ea=ea, eb=eb, box=box, s=sa_, sb=sb_, NB=NB, ua=ua, ub=ub, w=s.w[w], i=i, key=(j, dy, dx)))
                    y0, x0, y1, x1 = max(y, ty), max(x, tx), min(y + n, ty + 160), min(x + n, tx + 160); g = lambda v: (v.astype(np.float32) - s.st[w][0]) / s.st[w][1]
                    def put(u): v = V.copy(); v[:, y0 - y:y1 - y, x0 - x:x1 - x] = u[:, y0 - ty:y1 - ty, x0 - tx:x1 - tx]; return g(v)
                    return put(ua), put(ub), l.copy(), np.where(l == 255, 255, 1 - np.minimum(l, 1)).astype(np.uint8), g(V), (s.w[w], int(h[0]))
            raise AssertionError('no FE2 pair found')
        def at(s, k):
            X, Y = np.empty((16, px.NL, n, n), np.float32), np.empty((16, n, n), np.uint8)
            for j in range(8):
                r = np.random.default_rng([seed, 8686, k, j]); va, vb, la, lb, _, _ = s.duo(r); g, o, tl = r.standard_normal(3) * .1; q = int(r.integers(4)); f = r.random() < .5
                for m, v, l in ((j, va, la), (8 + j, vb, lb)): v = v * np.float32(np.exp(g)) + np.float32(o) + np.float32(tl) * z; v, l = np.rot90(v, q, axes=(1, 2)), np.rot90(l, q); X[m], Y[m] = (v[..., ::-1], l[..., ::-1]) if f else (v, l)
            return X, Y
# --- end
    p.__class__ = Swap; p.ink_ = ink; return p
def half(src): return sorted(src)[::2]      # (190) 3: the training places sorted by id, every second one from the first
def quarter(src): return sorted(src)[::4]      # (194) case 3: every fourth one from the first
class MixB:
    """(194): batch k of the base arm (RH / RQ) with its LAST 4 blank crops (slots 12..15) replaced by 2 swap pairs (pair i -> slots 12 + 2i (view a), 13 + 2i (view b)); train3mix.Mix's per-pair lines otherwise"""
    def __init__(s, real, paint, seed): s.real, s.paint, s.seed, s.k = real, paint, seed, 0
    def batch(s, rng): k = s.k; s.k += 1; return s.at(k)
    def at(s, k):
        X, Y = s.real.at(k); z = np.linspace(-1, 1, X.shape[1], dtype=np.float32)[:, None, None]
        for i in range(2):
            r = np.random.default_rng([s.seed, 8686, k, i]); va, vb, la, lb, _, _ = s.paint.duo(r); g, o, tl = r.standard_normal(3) * .1; q = int(r.integers(4)); f = r.random() < .5      # train3mix.Mix's own lines for pair i
            for m, v, l in ((12 + 2 * i, va, la), (13 + 2 * i, vb, lb)): v = v * np.float32(np.exp(g)) + np.float32(o) + np.float32(tl) * z; v, l = np.rot90(v, q, axes=(1, 2)), np.rot90(l, q); X[m], Y[m] = (v[..., ::-1], l[..., ::-1]) if f else (v, l)
        return X, Y
def pool(arm, a2, px, D, TU, W, c, s, src, ink):
    global MODE
    if arm in ('RH', 'RQ'): return T3.C.make(a2, px, D, TU, W, M.ts(c, s), src=T3.S.real_part(a2, D, TU, (half if arm == 'RH' else quarter)(src), s, 100))
    if arm in ('XH', 'XQ', 'XH3', 'XQ3'): MODE = 'FE3' if arm.endswith('3') else 'FE2'; return MixB(pool('RH' if arm.startswith('XH') else 'RQ', a2, px, D, TU, W, c, s, src, ink), swapped(L.pool0('S', a2, px, D, TU, W, c, s, src, ink), ink, px, M.ts(c, s)), M.ts(c, s))
    MODE = 'X' if arm == 'MX' else arm; real = T3.pool('RP', a2, px, D, TU, W, c, s, src, None); return real if arm == 'MB' else X.Mix(real, swapped(L.pool0('S', a2, px, D, TU, W, c, s, src, ink), ink, px, M.ts(c, s)), M.ts(c, s))
def code(): return {'train3arms5.py': A.md5f(os.path.abspath(__file__))} | X.code()
if __name__ == '__main__':
    p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'ink', 'out', 'todo')]; p.add_argument('--steps', type=int, required=True); p.add_argument('--device', default='cpu', choices=['cpu', 'cuda']); p.add_argument('--helpers', type=int, default=0); p.add_argument('--dry', action='store_true'); a = p.parse_args(); cg5, px, a2, run = A.frozen(); stem3.add(px, a2); import torch; torch.set_num_threads(2); stem3.full_precision(); cv2.setNumThreads(1); sp = json.load(open(a.split)); arm, c, s = a.todo.split(':'); s = int(s)
    assert arm != 'MM' or (KREF and BETA is not None), 'REFUSED: MM needs KREF and BETA written in'; assert arm != 'MR' or (KREF_R and BETA_R is not None), 'REFUSED: MR needs KREF_R and BETA_R written in'; assert arm != 'M2' or KREF_2, 'REFUSED: M2 needs KREF_2 written in'
    assert arm in ('MS', 'MH', 'MF', 'MN', 'MM', 'MR', 'M2', 'H1', 'FS', 'FM', 'FE', 'FE2', 'RH', 'RQ', 'XH', 'XQ', 'FE3', 'XH3', 'XQ3') and s in X.SEEDS[c] and (a.dry or a.steps == X.STEPS and G.STRONG == 1 and not G.DRYSET), 'REFUSED: not the filed run'; os.makedirs(a.out, exist_ok=True); nm = f'T3__{arm}__{c}__s{s}'; f = f'{a.out}/{nm}'; assert not os.path.exists(f + '.json'), 'done already'
    D, TU, W, src, ink = T3.world(a, px, a2, c, s, sp, True); z = pool(arm, a2, px, D, TU, W, c, s, src, ink); z = C.Ahead(z, a.helpers, a.steps) if a.helpers else z; t = time.time(); m, loss = a2.train(z, X.NET, M.ts(c, s), a.steps, a.device); torch.save({k: v.cpu() for k, v in m.state_dict().items()}, f + '.pt')
    json.dump(dict(arm=arm, cell=c, seed=s, net=X.NET, steps=a.steps, dry=a.dry, pairs=X.PAIRS, train_loss=loss, sec=time.time() - t, code=code(), weights=A.md5f(f + '.pt'), split=A.md5f(a.split), device=a.device, gpu=torch.cuda.get_device_name(0) if a.device == 'cuda' else a.device, torch=torch.__version__, precision=stem3.precision() | dict(params=stem3.dtypes(m))), open(f + '.json.tmp', 'w')); os.replace(f + '.json.tmp', f + '.json'); print(f'FE3.1 REDRAWS run total {REDRAWS[0]} (cap {REDRAW_CAP} per pair)', flush=True); print(f'RUN {nm}: {time.time() - t:.0f} s for {a.steps} steps', flush=True)

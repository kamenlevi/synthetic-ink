"""lab inkphys controls_dials.py: ONE quick check per dial of inkphys_dials.py (green = passes, red = the planted change is seen). Training side only:
"""
import json, sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import inkphys_dials as D

CG = 'LABS/first_painters/data/cgen5/pack'
VS = D.VS; OUT = {}
def say(k, d): OUT[k] = d; print(k, json.dumps(d, default=lambda x: round(float(x), 4)))

# ---------------- 1. scan filter: DC gain, and the bare-papyrus step vs real 0139 (SURFSTEP)
L, H, W = 17, 64, 64
F = np.zeros((L, H, W)); F[8, 16:48, 16:48] = 1.0
G = D.scan_filter(F, '0211')
say('scan_DC_gain', dict(ratio=G.sum() / F.sum(), green=bool(abs(G.sum() / F.sum() - 1) < .02)))
real = json.load(open(os.path.join(sys.argv[1], 'SURFSTEP.json')))['data']
r0139 = np.array(real['TR2_PHerc0139']['mean']); OFFS = np.arange(-6, 7)
def model_step(**over):
    """papyrus half-space (in-plane uniform) on the SV grid at 20 sub-voxel phases, through scan_filter, read like surfstep (half-level, integer alignment)"""
    rows = []
    for phi in np.linspace(0, 1, 20, endpoint=False):
        f = np.zeros((40, 8, 8)); z = np.arange(40)[:, None, None]; s = 14 + phi
        f[:] = np.clip(z + .5 - s, 0, 1); f[z[:, 0, 0] > 30] = 0
        g = D.scan_filter(f, '0211', pad=(10, 0, 0), **over)[:, 4, 4]
        p = 43.7 + 46 * g; air = 43.7; top = p.max(); half = air + (top - air) / 2; ab = p >= half; i = int(np.argmax(ab)); plateau = p[i:i + 4].max()
        rows.append([(p[i + o] - air) / (plateau - air) for o in OFFS])
    return np.mean(rows, 0)
m = model_step(); mp = model_step(sD=3.0)
sel = (OFFS >= -3) & (OFFS <= 1)
d_eff = float(np.abs(m[sel] - r0139[sel]).max()); d_pl = float(np.abs(mp[sel] - r0139[sel]).max())
rr = np.array(real['TR2_PHerc0139_even']['undershoot']), np.array(real['TR2_PHerc0139_odd']['undershoot'])
say('scan_step_vs_real_0139', dict(model_o_m3_to_p1=m[sel].round(3).tolist(), real=r0139[sel].round(3).tolist(), maxdiff_effective=d_eff, green=bool(d_eff < .06),
                                   planted_sD3=mp[sel].round(3).tolist(), maxdiff_planted=d_pl, red=bool(d_pl > .15),
                                   real_vs_real_undershoot_even_odd=[float(rr[0]), float(rr[1])], real_vs_real_green=bool(abs(rr[0] - rr[1]) < .03),
                                   note='the effective blur sD 15 was chosen on these same 0139 blocks (SURFSTEP physics grid): this is a fit check, not an independent test'))

# ---------------- 2. physical ink on real TR2 hosts: does the paint land on the host's own surface?
sv = np.load(f'{CG}/sv_0.npy', mmap_mode='r'); t = np.load(f'{CG}/t_0.npy', mmap_mode='r')
st = json.load(open(f'{CG}/STORES.json'))['stores']; man = {w['win']: w for w in json.load(open(f'{CG}/MANIFEST_V5.json'))['windows']}
idx = sorted(v[1] for k, v in st.items() if v[0] == '0' and man[k]['sample'] in ('PHerc0139', 'PHerc0814') and man[k]['fold'] == 0 and man[k]['part'] == 'train')
rng = np.random.default_rng(2112); Y, X = np.mgrid[:160, :160]; K = (Y - 80) ** 2 + (X - 80) ** 2 < 22 ** 2; K &= ~((Y - 80) ** 2 + (X - 80) ** 2 < 10 ** 2)   # a ring 'o', stroke 12 px
w = D.halo_weight(K)                         # = FE's curve (lam 0)
offs_eff, offs_fix, prof_rows = [], [], []
for i in rng.choice(idx, min(80, len(idx)), replace=False):
    a = np.asarray(sv[i]); lab = np.asarray(t[i])
    for _ in range(20):
        y0, x0 = rng.integers(0, a.shape[1] - 160), rng.integers(0, a.shape[2] - 160)
        if (lab[y0:y0 + 160, x0:x0 + 160] >= 64).any() or (a[:, y0:y0 + 160, x0:x0 + 160] == 0).any(): continue
        B = a[:, y0:y0 + 160, x0:x0 + 160].astype(np.float64)
        s, flip = D.surface_map(B)
        if not np.isfinite(s[K]).mean() > .8: continue
        O, info = D.physical_ink(B, K, w, 0.10, '0211')
        prof = O[:, K].mean(1); zpk = float(np.argmax(prof) if not flip else np.argmax(prof))
        sk = float(np.nanmedian(s[K])); offs_eff.append((zpk - sk) * (-1 if flip else 1))
        # planted: the same paint at a fixed layer 8 (fallback-only placement, surface ignored)
        Ff = D.scan_filter(D.slab(B.shape, np.full(K.shape, 8.0), w, 1.0, .5, +1), '0211'); zf = float(np.argmax(Ff[:, K].mean(1)))
        offs_fix.append((zf - sk) * (-1 if flip else 1))
        # depth profile relative to round(surface), log(mean(B + O) / mean(B)) over K: the E3-like row
        r_ = int(round(sk)); lp = []
        for o in range(-3, 7):
            z = r_ + (o if not flip else -o)
            lp.append(float(np.log((B[z][K] + O[z][K]).mean() / B[z][K].mean())) if 0 <= z < 17 else np.nan)
        prof_rows.append(lp)
oe, of = np.array(offs_eff), np.array(offs_fix)
P = np.nanmean(np.array(prof_rows), 0)
say('physical_ink_lands_on_surface', dict(n=len(oe), peak_minus_surface_median=float(np.median(oe)), iqr=[float(np.percentile(oe, 25)), float(np.percentile(oe, 75))],
                                         green=bool(0.5 <= np.median(oe) <= 2.5 and np.percentile(oe, 75) - np.percentile(oe, 25) <= 2),
                                         planted_fixed_layer8_median=float(np.median(of)), planted_iqr=[float(np.percentile(of, 25)), float(np.percentile(of, 75))],
                                         red=bool(np.percentile(of, 75) - np.percentile(of, 25) > 2 or abs(np.median(of) - np.median(oe)) > 1.5),
                                         depth_row_o_m3_to_p6=[round(float(v), 4) for v in P],
                                         real_TR2_E3_o_m3_to_p6=[.017, .018, .019, .049, .095, .098, .045, -.010, -.040, -.036]))

# ---------------- 3. halo tail vs P4B real EDGE bins (training side), through the scan
P4B = [(.0813, .0520, .1105), (.0659, .0408, .0910), (.0553, .0326, .0780), (.0450, .0235, .0664), (.0348, .0146, .0549), (.0282, .0089, .0475), (.0242, .0057, .0426), (.0185, .0009, .0360), (.0105, -.0054, .0264)]
BINS = [(-99, -6), (-6, -4), (-4, -2), (-2, 0), (0, 2), (2, 4), (4, 6), (6, 8), (8, 11)]
Kb = np.zeros((96, 160), bool); Kb[:, 68:92] = True     # a vertical stroke 24 px wide
sd = D.signed_distance(Kb)
def edge_bins(lam, scan='PARIS4'):
    w_ = D.halo_weight(Kb, lam); F = np.zeros((17, 96, 160)); F[8] = w_; F[9] = w_
    f = D.scan_filter(F, scan)[8:10].mean(0)[24:72]; s_ = sd[24:72]
    v = np.array([f[(s_ > a) & (s_ <= b)].mean() for a, b in BINS]); ring = f[(s_ >= 8) & (s_ <= 20)].mean() / v[0]
    return v / v[0] * P4B[0][0], float(ring)
for lam in (0.0, 4.0, 7.0, 10.0):
    v, ring = edge_bins(lam)
    inside = [bool(lo <= x <= hi) for x, (_, lo, hi) in zip(v, P4B)]
    say(f'halo_lam{lam:g}', dict(bins=v.round(4).tolist(), all_bins_in_P4B_99=bool(all(inside)), bins_in=sum(inside), ring_8_20_over_deep=ring,
                                 real_ring_TR2=round(.013 / .108, 3), real_P4B_8_11_over_deep=round(.0105 / .0813, 3)))

# ---------------- 4. grain, damage, strength: dial in -> dial out; OFF is the identity
g0 = D.grain_field((17, 64, 64), rng, 0.0); g3 = D.grain_field((17, 64, 64), rng, 0.3)
say('grain', dict(off_identity=bool((g0 == 1).all()), z_in=0.3, cv_out=float(g3.std()), green=bool(abs(g3.std() - .3) < .03), status='UNPROVEN vs real'))
f0 = D.damage_field(K, rng); f1 = D.damage_field(K, rng, n_cracks=2, n_pits=3, flake=.2)
say('damage', dict(off_identity=bool((f0 == 1).all()), loss_share_in_K=float(1 - f1[K].mean()), green=bool(0 < 1 - f1[K].mean() < .6), status='UNPROVEN vs real'))
ks = np.array([D.strength_spread(1.0, rng, .5) for _ in range(4000)])
say('strength', dict(off_identity=D.strength_spread(0.7, rng, 0.0) == 0.7, sd_log_in=.5, sd_log_out=float(np.log(ks).std()), green=bool(abs(np.log(ks).std() - .5) < .05), status='UNPROVEN vs real'))

# ---------------- 5. elastic warp on real TR2 outlines: copies leave the near-copy band but stay letter-like
comps = []
for i in idx[:40]:
    lab = np.asarray(t[i])
    from scipy import ndimage as ndi
    ink = lab >= 128; cl, nc = ndi.label(ndi.binary_closing(ink, iterations=3) & ink)
    for v in range(1, nc + 1):
        m = cl == v
        if 400 <= m.sum() and np.ptp(np.nonzero(m)[0]) < 130 and np.ptp(np.nonzero(m)[1]) < 130:
            ys, xs = np.nonzero(m); cy, cx = int(ys.mean()), int(xs.mean())
            if 80 <= cy < lab.shape[0] - 80 and 80 <= cx < lab.shape[1] - 80: comps.append(m[cy - 80:cy + 80, cx - 80:cx + 80])
    if len(comps) >= 200: break
C = np.stack([D.canon24(c) for c in comps]); n = len(C)
Dm = 1 - np.minimum(C[:, None], C[None]).sum(2) / np.maximum(np.maximum(C[:, None], C[None]).sum(2), 1e-9); np.fill_diagonal(Dm, np.inf)
nn_real = np.sort(Dm, 1)[:, 0]
res = {}
for amp in (0.0, 1.5, 3.0, 4.5, 6.0):
    d = [D.shape_dist(c, D.elastic_warp(c, rng, amp, 12.0)) for c in comps[:120]]
    res[amp] = dict(median_dist_to_original=float(np.median(d)), share_below_010=float(np.mean(np.array(d) < .10)))
say('warp', dict(n_outlines=n, real_TR2_nn_median=float(np.median(nn_real)), real_TR2_near_copy=float(np.mean(nn_real < .10)), by_amp=res,
                 planted_amp0_red=bool(res[0.0]['share_below_010'] == 1.0),
                 green_amp=[a for a, r in res.items() if a > 0 and .10 <= r['median_dist_to_original'] <= .16],
                 note='target: a warped copy should sit about as far from its source as real letters sit from their nearest neighbour (P4B NN median .159), i.e. out of the near-copy band (< .10)'))
json.dump(OUT, open(os.path.join(sys.argv[1], 'CONTROLS_DIALS.json'), 'w'), indent=1, default=float)

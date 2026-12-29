"""controls for inkphys_sf2 (confined SF) vs inkphys_sf (old; must FAIL confinement). O built as dv.fe3_dv builds it (w_fe edge, 4 layers). Outlines: synthetic ring + 40 painted K from PAINT_v2c2off_B (P4A hosts), some pushed to the tile margin."""
import sys, os, json, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import inkphys_sf as S1, inkphys_sf2 as S2, inkphys_dials as IP
Y, X = np.mgrid[:160, :160]; r2 = (Y - 80) ** 2 + (X - 80) ** 2; Ks = [(r2 < 484) & (r2 >= 100)]
P = np.load(f'{H}/out/crops/PAINT_v2c2off_B.npz')['K']; rng = np.random.default_rng(0)
for n, i in enumerate(rng.choice(len(P), 40, replace=False)):
    ys, xs = np.nonzero(P[i]); c = P[i][ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(bool); K = np.zeros((160, 160), bool); y, x = (12, 12) if n % 2 else (30, 30); K[y:y + c.shape[0], x:x + c.shape[1]] = c; Ks.append(K)
def paint(K, s, sg=1.0):
    w = IP.halo_weight(K); O = np.zeros((17, 160, 160))
    for o, A in zip((-1, 0, 1, 2), (.0647, .1040, .1243, .1040)):
        if 0 <= s + o < 17: O[s + o] = sg * 75 * A * w
    return O
R = {k: dict(reach=0.0, out_abs=0.0, dose=[], scale=[], prof=[], edge=[]) for k in ('old', 'new')}; inp = []
for K in Ks:
    sd = IP.signed_distance(K); O = paint(K, 8); inp.append(O[7:13, K].mean(1))
    for nm, M in (('old', S1), ('new', S2)):
        G = M.apply(O, K=K, s=8, scan='PARIS4', top_off=2.0); nz = (G != 0).any(0); r = R[nm]
        r['reach'] = max(r['reach'], float(sd[nz].max())); r['out_abs'] = max(r['out_abs'], float(np.abs(G[:, sd >= 11]).sum() / np.abs(O).sum())); r['dose'].append(G.sum() / O.sum()); r['prof'].append(G[7:13, K].mean(1))
        r['edge'].append([G[:, (sd >= a) & (sd < b)].sum() / O.sum() for a, b in ((0, 4), (4, 8), (8, 11))])
    a, b = S1.apply(O, K=K, s=8, scan='PARIS4', top_off=2.0), S2.apply(O, K=K, s=8, scan='PARIS4', top_off=2.0); R['new']['scale'].append(float(b[10][K].sum() / a[10][K].sum()))
out = {'n_outlines': len(Ks), 'input_reach': float(max(IP.signed_distance(K)[paint(K, 8).any(0)].max() for K in Ks)), 'input_K_profile_o-1..+4': np.mean(inp, 0).round(3).tolist()}
for nm in R:
    r = R[nm]; out[nm] = dict(reach_max=r['reach'], abs_paint_outside_share=r['out_abs'], dose_min=float(min(r['dose'])), dose_max=float(max(r['dose'])), K_profile=np.mean(r['prof'], 0).round(3).tolist(), dose_share_sd_0_4_8_11=np.mean(r['edge'], 0).round(4).tolist())
out['new']['scale_vs_old_min_med_max'] = [float(f(R['new']['scale'])) for f in (np.min, np.median, np.max)]
K = Ks[0]; out['scale_by_s'] = {}
for s in range(2, 14):
    a, b = S1.apply(paint(K, s), K=K, s=s, top_off=2.0), S2.apply(paint(K, s), K=K, s=s, top_off=2.0); l = min(s + 2, 16); out['scale_by_s'][s] = round(float(b[l][K].sum() / a[l][K].sum()), 4)
O = paint(K, 8); neg = S2.apply(-O, K=K, s=8, top_off=2.0); pos = S2.apply(O, K=K, s=8, top_off=2.0); out['negative_paint_is_mirror'] = bool(np.allclose(neg, -pos))
mix = O.copy(); sdK = IP.signed_distance(K); mix[:, (sdK > 4) & (sdK < 9)] *= -1; m = S2.apply(mix, K=K, s=8, top_off=2.0); out['mixed_sign_finite_confined'] = bool(np.isfinite(m).all() and not m[:, sdK >= 11].any())
out['deterministic'] = bool(np.array_equal(pos, S2.apply(O, K=K, s=8, top_off=2.0))); out['zero_paint_zero'] = bool(not S2.apply(O * 0, K=K, s=8).any())
out['old_fails_as_it_must'] = bool(out['old']['reach_max'] > 100 and out['old']['abs_paint_outside_share'] > 0)
out['green'] = bool(out['new']['reach_max'] < 11 and out['new']['abs_paint_outside_share'] == 0 and abs(out['new']['dose_min'] - 1) < 1e-9 and abs(out['new']['dose_max'] - 1) < 1e-9 and out['negative_paint_is_mirror'] and out['mixed_sign_finite_confined'] and out['deterministic'] and out['zero_paint_zero'] and out['old_fails_as_it_must'])
json.dump(out, open(f'{H}/out/CONTROLS_SF2.json', 'w'), indent=1); print(json.dumps(out, indent=1))

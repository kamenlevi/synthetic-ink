"""lab inkphys predict.py: a thin ink slab through each scan's H (tf.py), sampled like the real rows; compared with FILED real numbers only (no data read).
Depth: own - NEAR profile of a wide letter (in-plane uniform), slab thickness t (um), top at the surface, layer grid phase averaged (round(frame)), optional frame jitter sigma_a (vox).
Edge: a stroke of width W px, signed distance bins as difftable / REALISM2, layers r+1..r+3 averaged, optional non-scan in-plane spread sigma_L (px; label jitter / ink spread).
"""
import json, sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tf as TF

VS = TF.VS
# ---------------- FILED real rows (sources in PREDICT_vs_REAL.md)
TR2_DEPTH = dict(off=[-3, -2, -1, 0, 1, 2, 3, 4, 5, 6], val=[.017, .018, .019, .049, .095, .098, .045, -.010, -.040, -.036],
                 src='RESULT_DEPTH (depth/out/TABLES.txt 30a1e4b9) Part A (d) E3 rise row; s+6 from text (-.036)', ci={0: [.012, .080], 1: [.054, .138], 2: [.048, .148], 3: [-.010, .098]})
TR2_EDGE = dict(sd=[-7, -5, -3, -1, 1, 3, 5, 7], val=[1, .833, .769, .667, .583, .500, .389, .269], ring_8_20=.013 / .108,
                src='YS_FE (train3arms15 ebc6a6be line 131) = RESULT_REALISM2 1103678a TR2 (i) EDGE, REAL - NEAR net of ring .013, over deep .108; ring 8-20 px = +.013')
P4B_DEPTH = dict(off=[-1, 0, 1, 2], val=[.0092, .0324, .0672, .0750], src='TABLE_P4B_CAL_A_c2off_U.txt real column (P4B real teacher letters, frame s, E4 rows)')
P4B_EDGE = dict(bins=[(-11, -6), (-6, -4), (-4, -2), (-2, 0), (0, 2), (2, 4), (4, 6), (6, 8), (8, 11)], val=[.0813, .0659, .0553, .0450, .0348, .0282, .0242, .0185, .0105],
                src='TABLE_P4B_CAL_A_c2off_U.txt real column, EDGE rows')

def depth_profile(S, r, t_um, sigma_a=0.0, sD=None, offs=np.arange(-6, 10), dz=0.25):
    """mean SV value at layer offsets o relative to round(surface), for a unit-contrast slab [0, t] below the surface (z > 0 into papyrus)"""
    x, h = TF.psf1d(S, r, 'z', sD, dx=dz, L=1600.0)
    slab = ((x >= 0) & (x < t_um)).astype(float)
    prof = np.convolve(slab, h, mode='same') * dz          # response on the fine grid; x = depth (um) from the surface
    if sigma_a > 0:
        g = np.exp(-0.5 * (x / (sigma_a * VS)) ** 2); g /= g.sum(); prof = np.convolve(prof, g, mode='same')
    # layer o is centred at (o + phi) * VS, phi ~ U[-.5, .5) (round()): average over phi
    phis = np.linspace(-.5, .5, 21)[:-1] + .025
    return np.array([np.mean(np.interp((o + phis) * VS, x, prof)) for o in offs]), offs

def fit_amp_shift(model_fn, real_off, real_val, shifts=np.arange(-3, 3.01, .25)):
    best = None
    for sh in shifts:
        m = model_fn(np.asarray(real_off) - sh)
        a = float(np.dot(m, real_val) / max(np.dot(m, m), 1e-12))
        res = float(np.sqrt(np.mean((a * m - np.asarray(real_val)) ** 2)))
        if best is None or res < best[0]: best = (res, a, float(sh))
    return best

def edge_curve(S, r, t_um, W_px=24, sigma_L=0.0, sD=None, layers=(1, 2, 3), dx=1.0):
    """2D (x, z) field: a slab of thickness t under a stroke of width W px; returns signed distance (px, negative inside) and the layer-averaged value"""
    nx, nz = 2048, 512
    x = (np.arange(nx) - nx // 2) * dx; z = (np.arange(nz) - nz // 4) * dx
    X, Z = np.meshgrid(x, z, indexing='ij')
    half = W_px * VS / 2
    obj = ((np.abs(X) < half) & (Z >= 0) & (Z < t_um)).astype(float)
    kx = np.fft.fftfreq(nx, dx); kz = np.fft.fftfreq(nz, dx); KX, KZ = np.meshgrid(kx, kz, indexing='ij')
    H = TF.H_scan(np.sqrt(KX ** 2 + KZ ** 2), S, r, sD) * TF.H_sv(np.abs(KX), S, 'xy') * TF.H_sv(np.abs(KZ), S, 'z')
    if sigma_L > 0: H = H * np.exp(-2 * np.pi ** 2 * (sigma_L * VS) ** 2 * KX ** 2)
    f = np.real(np.fft.ifft2(np.fft.fft2(obj) * H))
    zs = np.concatenate([(l + np.linspace(-.5, .5, 9)) * VS for l in layers])
    prof = np.mean([f[:, np.argmin(np.abs(z - zz))] for zz in zs], axis=0)
    sd = (np.abs(x) - half) / VS
    return sd, prof

def edge_stats(sd, prof):
    deep = prof[sd <= -6].mean() if (sd <= -6).any() else np.nan
    ys = [float(np.interp(s, sd[x_sorted], prof[x_sorted]) / deep) for s in TR2_EDGE['sd'] for x_sorted in [np.argsort(sd)]]
    bins = [float(prof[(sd > a) & (sd <= b)].mean() / deep) if a > -11 else float(prof[(sd <= b) & (sd > -W_GUARD)].mean() / deep) for a, b in P4B_EDGE['bins']]
    ring = float(prof[(sd >= 8) & (sd <= 20)].mean() / deep)
    under = float(prof[sd > 0].min() / deep); under_at = float(sd[sd > 0][np.argmin(prof[sd > 0])])
    over = float(prof[sd < 0].max() / deep)
    return dict(curve_at_TR2_sd=ys, P4B_bins_over_deep=bins, ring_8_20_over_deep=ring, undershoot_over_deep=under, undershoot_at_px=under_at, inner_overshoot_over_deep=over)
W_GUARD = 12

if __name__ == '__main__':
    od = sys.argv[1] if len(sys.argv) > 1 else 'out'; os.makedirs(od, exist_ok=True)
    out = dict(real=dict(TR2_DEPTH=TR2_DEPTH, TR2_EDGE=TR2_EDGE, P4B_DEPTH=P4B_DEPTH, P4B_EDGE=P4B_EDGE), depth=[], edge=[])
    S0, SP = TF.SCANS['0211'], TF.SCANS['PARIS4']
    # ---- depth: TR2 (0211 protocol)
    print('DEPTH vs TR2 (i) E3 (0211 protocol). real:', TR2_DEPTH['val'])
    for r in (0.3, 1.0, 1.25, 1.7):
        for sD in S0['sD_range']:
            for t in (4.7, 9.4, 18.7, 28.1):
                for sa in (0.0, 0.5, 1.0, 1.5):
                    fn = lambda o, r=r, t=t, sa=sa, sD=sD: np.interp(o, *depth_profile(S0, r, t, sa, sD)[::-1])
                    res, a, sh = fit_amp_shift(fn, TR2_DEPTH['off'], TR2_DEPTH['val'])
                    m = a * fn(np.asarray(TR2_DEPTH['off']) - sh)
                    out['depth'].append(dict(scan='0211', r=r, sD=sD, t_um=t, sigma_a=sa, rms=res, amp=a, shift=sh, model=[round(float(v), 4) for v in m]))
    best = sorted([d for d in out['depth'] if d['scan'] == '0211'], key=lambda d: d['rms'])
    for d in best[:8]: print('  best', {k: d[k] for k in ('r', 'sD', 't_um', 'sigma_a', 'rms', 'amp', 'shift')}, d['model'])
    for r in (0.3, 1.25):
        d = [x for x in out['depth'] if x['r'] == r and x['sD'] == 3.0 and x['t_um'] == 9.4 and x['sigma_a'] == 0.0][0]
        print('  physics-only (sD 3, t 9.4, sigma_a 0) r', r, 'rms', round(d['rms'], 4), d['model'])
    # raw physics shapes (unit contrast) for the table
    for name, S in (('0211', S0), ('PARIS4', SP)):
        for r in (0.3, 1.0, TF.db_compton(S['E']) * 0.97 / S['db']):
            for t in (4.7, 9.4, 18.7, 28.1):
                p, offs = depth_profile(S, r, t, 0.0, S['sD'])
                out.setdefault('depth_shapes', []).append(dict(scan=name, r=round(float(r), 3), t_um=t, offs=offs.tolist(), unit_slab=[round(float(v), 4) for v in p],
                                                              peak_over_t=float(p.max() / (t / VS)), min_after_peak=float(p[np.argmax(p):].min() / p.max()), min_before_peak=float(p[:np.argmax(p)].min() / p.max())))
    print('PHYSICS-ONLY DEPTH SHAPES (unit slab, sigma_a 0, nominal sD), offsets', list(range(-6, 10)))
    for d in out['depth_shapes']:
        print(f"  {d['scan']:6s} r {d['r']:.2f} t {d['t_um']:5.1f}um: " + ' '.join(f"{v/max(d['unit_slab']):+.2f}" for v in d['unit_slab']) + f"  | lobe after {d['min_after_peak']:+.2f} before {d['min_before_peak']:+.2f}")
    # ---- P4B depth: shape only (4 points)
    print('DEPTH vs P4B (Paris4 pipeline): real', P4B_DEPTH['val'])
    for r in (0.3, 1.0, 1.65):
        for t in (4.7, 9.4, 18.7, 28.1):
            for sa in (0.0, 0.5, 1.0, 1.5):
                fn = lambda o, r=r, t=t, sa=sa: np.interp(o, *depth_profile(SP, r, t, sa, SP['sD'])[::-1])
                res, a, sh = fit_amp_shift(fn, P4B_DEPTH['off'], P4B_DEPTH['val'])
                out['depth'].append(dict(scan='PARIS4', r=r, sD=SP['sD'], t_um=t, sigma_a=sa, rms=res, amp=a, shift=sh, model=[round(float(v), 4) for v in a * fn(np.asarray(P4B_DEPTH['off']) - sh)]))
    bp = sorted([d for d in out['depth'] if d['scan'] == 'PARIS4'], key=lambda d: d['rms'])
    for d in bp[:5]: print('  best', {k: d[k] for k in ('r', 't_um', 'sigma_a', 'rms', 'amp', 'shift')}, d['model'])
    # ---- edge
    print('EDGE. TR2 real at sd', TR2_EDGE['sd'], TR2_EDGE['val'], 'ring', round(TR2_EDGE['ring_8_20'], 3))
    print('      P4B real bins / deep', [round(v / P4B_EDGE['val'][0], 3) for v in P4B_EDGE['val']])
    for name, S, rr in (('0211', S0, (0.3, 1.25)), ('PARIS4', SP, (0.3, 1.65))):
        for r in rr:
            for sL in (0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0):
                sd, prof = edge_curve(S, r, 9.4, 24, sL, S['sD'])
                e = edge_stats(sd, prof); e.update(scan=name, r=r, sigma_L=sL, t_um=9.4)
                real = np.array(TR2_EDGE['val']) if name == '0211' else None
                if name == '0211': e['rms_vs_TR2'] = float(np.sqrt(np.mean((np.array(e['curve_at_TR2_sd']) - real) ** 2)))
                else: e['rms_vs_P4B'] = float(np.sqrt(np.mean((np.array(e['P4B_bins_over_deep']) - np.array(P4B_EDGE['val']) / P4B_EDGE['val'][0]) ** 2)))
                out['edge'].append(e)
                print(f"  {name:6s} r {r:.2f} sigma_L {sL:3.0f}px: curve " + ' '.join(f"{v:.2f}" for v in e['curve_at_TR2_sd']) + f" | P4B bins " + ' '.join(f"{v:.2f}" for v in e['P4B_bins_over_deep']) +
                      f" | ring8-20 {e['ring_8_20_over_deep']:+.3f} undershoot {e['undershoot_over_deep']:+.3f}@{e['undershoot_at_px']:.1f}px inner over {e['inner_overshoot_over_deep']:.2f}" +
                      (f" | rms TR2 {e['rms_vs_TR2']:.3f}" if name == '0211' else f" | rms P4B {e['rms_vs_P4B']:.3f}"))
    json.dump(out, open(os.path.join(od, 'PREDICT.json'), 'w'), indent=1)
    print('wrote', os.path.join(od, 'PREDICT.json'))
